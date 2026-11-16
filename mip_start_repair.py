"""JMIP repair with phase timings in the notebook log.

The JSON timing record separates preparation, solving, validation, and optional
neighborhood improvement. Timings use an independent clock without changing the
existing repair deadline or returned solution fields.

The opt-in compact search bounds column alternatives and uses a separate
cancellation-first repair with a validation reserve and cooperative deadline.
Only fully validated solutions are published; standard repair stays unchanged.
"""

from collections import defaultdict
from copy import copy, deepcopy
import json
from time import monotonic, perf_counter

from gurobipy import GRB


def restore_gfp_candidates(rmp, candidates, materialize):
    """Re-admit GFP columns through the master's maintenance and shift gates."""
    for candidate in candidates:
        for loco, path in candidate["locos"].items():
            rmp._add_loco_column(loco, path)
        for driver, paths in candidate["drivers"].items():
            for path in paths:
                rmp._add_driver_column(driver, path)
    rmp.m.update()
    z_index = {
        (key[0], tuple(map(str, path))): key
        for key, path in rmp.loco_col_trips.items()
    }
    y_index = {
        (key[0], tuple(map(str, path))): key
        for key, path in rmp.drv_col_trips.items()
    }
    resolved = []
    missing = 0
    for candidate in candidates:
        z_keys, y_keys = set(), set()
        for loco, path in candidate["locos"].items():
            key = z_index.get((loco, tuple(map(str, materialize(loco, path)))))
            if key is None:
                missing += 1
            else:
                z_keys.add(key)
        for driver, paths in candidate["drivers"].items():
            for path in paths:
                key = y_index.get((driver, tuple(map(str, path))))
                if key is None:
                    missing += 1
                else:
                    y_keys.add(key)
        resolved.append({"z": z_keys, "y": y_keys})
    print(
        f"  GFP start candidates: {len(resolved)} passes, "
        f"{missing} paths rejected/trimmed by master admission"
    )
    return resolved


def _top_columns(variables, lp_values, protected, limit):
    by_resource = defaultdict(list)
    keep = set(protected)
    for key, var in variables.items():
        if var.UB < 0.5:
            continue
        value = lp_values.get(key, 0.0)
        by_resource[key[0]].append((value, key))
        if value > 1e-7 or var.LB > 0.5:
            keep.add(key)
    for columns in by_resource.values():
        columns.sort(key=lambda item: (-item[0], str(item[1])))
        keep.update(key for _, key in columns[:limit])
    return keep


def _check_values(model, values, *, deadline=None):
    """Check all bounds and master rows before publishing a complete start."""
    def check_deadline():
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError("Joint start validation exhausted its repair budget")

    check_deadline()
    variables = model.getVars()
    if len(values) != len(variables):
        raise ValueError("Joint start has the wrong number of variable values")
    tolerance = 1e-5
    for index, (var, value) in enumerate(zip(variables, values)):
        if index % 256 == 0:
            check_deadline()
        if value < var.LB - tolerance or value > var.UB + tolerance:
            raise ValueError(f"Joint start violates bound: {var.VarName}")
    for index, constraint in enumerate(model.getConstrs()):
        if index % 256 == 0:
            check_deadline()
        row = model.getRow(constraint)
        lhs = sum(
            row.getCoeff(i) * values[row.getVar(i).index]
            for i in range(row.size())
        )
        residual = lhs - constraint.RHS
        if (
            constraint.Sense == "<" and residual > tolerance
            or constraint.Sense == ">" and residual < -tolerance
            or constraint.Sense == "=" and abs(residual) > tolerance
        ):
            raise ValueError(f"Joint start violates row: {constraint.ConstrName}")
    check_deadline()


def compact_column_keys(variables, lp_values, paths, protected, productive_tokens,
                        canceled_tokens, per_resource):
    """Bound route alternatives while retaining mandatory and trip-covering keys."""
    available = {key for key, var in variables.items() if var.UB > 0.5}
    keep = (set(protected) & available) | {
        key for key in available if variables[key].LB > 0.5
    }
    # Shorter routes win zero-LP ties, avoiding large activation chains that
    # contribute no more LP support than compact alternatives.
    ranked = sorted(available, key=lambda key: (
        -lp_values.get(key, 0.0), len(paths.get(key, ())),
        variables[key].Obj, str(key),
    ))
    counts = defaultdict(int)
    alternatives = defaultdict(list)
    for key in ranked:
        if counts[key[0]] < per_resource:
            keep.add(key)
            counts[key[0]] += 1
        for token in set(map(str, paths.get(key, ()))):
            if token in productive_tokens:
                options = alternatives[token]
                if len(options) < 2 and all(option[0] != key[0] for option in options):
                    options.append(key)
    covered = {str(token) for key in keep for token in paths.get(key, ())}
    for token in sorted(productive_tokens):
        options = alternatives.get(token, ())
        if token in canceled_tokens:
            keep.update(options)
        elif token not in covered and options:
            keep.add(options[0])
            covered.update(map(str, paths.get(options[0], ())))
    return keep


def _pax_link_conflicts(rmp, candidate_y, values):
    """Duties whose trip that a passenger cannot replace is canceled in values."""
    links = getattr(rmp, "pax_link", None)
    if not links:
        return set()
    p_by_str = {str(token): var for token, var in rmp.p.items()}
    return {
        key for key in candidate_y
        if any(
            (key[0], str(token)) in links and values[p_by_str[str(token)].index] > 0.5
            for token in rmp.drv_col_trips.get(key, ()) if str(token) in p_by_str
        )
    }


def _gfp_exact_values(rmp, candidate, coupling_rows):
    """Evaluate a GFP plan exactly: its routes and duties, with each route active
    only up to its first locomotive token whose crew row lacks spare coverage."""
    model = rmp.m
    allowed_z = {key for key, var in rmp.z.items() if var.UB > 0.5}
    if not candidate["z"] or any(key not in allowed_z for key in candidate["z"]) or any(
        key not in rmp.y or rmp.y[key].UB < 0.5 for key in candidate["y"]
    ):
        return None
    values = _candidate_values(rmp, candidate, allowed_z)
    for var in rmp.a.values():
        values[var.index] = 0.0
    constraints = model.getConstrs()
    capacity = {}
    used = defaultdict(float)

    def spare(row):
        if row not in capacity:
            expr = model.getRow(constraints[row])
            capacity[row] = sum(
                -expr.getCoeff(i) * values[expr.getVar(i).index]
                for i in range(expr.size()) if expr.getCoeff(i) < 0
            )
        return capacity[row] - used[row]

    def crew_rows(var):
        column = model.getCol(var)
        return [
            column.getConstr(i).index for i in range(column.size())
            if column.getConstr(i).index in coupling_rows
        ]

    productive = {str(token) for token in rmp.p}
    blockers, tails = defaultdict(int), defaultdict(int)
    activated = set()
    for key in sorted(candidate["z"], key=str):
        path = rmp.loco_col_trips[key]
        for pos, token in enumerate(path):
            var = rmp.a[key[0], key[1], pos]
            rows = crew_rows(var)
            if any(spare(row) < 1 - 1e-6 for row in rows):
                text = str(token)
                if text.startswith("dh_start_"):
                    kind = "dh_start"
                elif text.startswith("dh_"):
                    following = rmp.a.get((key[0], key[1], pos + 1))
                    kind = "dh_to_driverless" if following is not None and not crew_rows(following) else "dh"
                else:
                    kind = "trip"
                blockers[kind] += 1
                tails[kind] += sum(str(t) in productive and str(t) not in activated for t in path[pos:])
                break
            for row in rows:
                used[row] += 1
            values[var.index] = 1.0
            activated.add(str(token))
    for token, var in rmp.p.items():
        values[var.index] = float(str(token) not in activated)
    conflicts = _pax_link_conflicts(rmp, candidate["y"], values)
    if conflicts:
        # Those duties rely on a canceled trip no passenger could replace; drop
        # them and re-evaluate the crew coverage of the routes without them.
        return _gfp_exact_values(
            rmp, {**candidate, "y": set(candidate["y"]) - conflicts}, coupling_rows
        )
    cancellations = sum(values[var.index] > 0.5 for var in rmp.p.values())
    return values, cancellations, dict(blockers), dict(tails)


def exact_gfp_start(rmp, candidates, deadline):
    """Return the best verified exact GFP plan as (values, cancellations, candidate)."""
    model = rmp.m
    coupling_rows = {row.index for row in rmp.coupling.values()}
    best = None
    scores = []
    for candidate in candidates:
        if monotonic() >= deadline:
            break
        result = _gfp_exact_values(rmp, candidate, coupling_rows)
        if result is None:
            scores.append(None)
            continue
        values, cancellations, blockers, tails = result
        scores.append(cancellations)
        if best is None or cancellations < best[1]:
            best = (values, cancellations, candidate, blockers, tails)
    print(f"  Exact GFP start: pass cancellations {scores}")
    if best is None:
        return None
    values, cancellations, candidate, blockers, tails = best
    print(
        f"  Exact GFP start: best {cancellations} cancellations; routes stopped by "
        f"uncrewed {blockers} losing productive tail trips {tails}"
    )
    try:
        _check_values(model, values, deadline=deadline)
    except (TimeoutError, ValueError) as error:
        print(f"  Exact GFP start rejected: {error}")
        return None
    return values, cancellations, candidate


def _crew_prefix_start(rmp, repair, candidate, time_budget_s, start_values=None):
    """Crew a GFP route selection, leaving activation prefixes and duties free."""
    started = monotonic()
    copied = repair.getVars()
    by_loco = defaultdict(list)
    for key in candidate["z"]:
        if key not in rmp.z or rmp.z[key].UB < 0.5:
            print("  Crew-prefix repair skipped: GFP route is unavailable")
            return None
        by_loco[key[0]].append(key)
    if not by_loco or any(len(keys) != 1 for keys in by_loco.values()):
        print("  Crew-prefix repair skipped: GFP has no unambiguous locomotive plan")
        return None
    bounds = []
    try:
        for key, var in rmp.z.items():
            if key[0] not in by_loco:
                continue
            selected = float(key == by_loco[key[0]][0])
            if selected < var.LB or selected > var.UB:
                print("  Crew-prefix repair skipped: GFP conflicts with mandatory route bounds")
                return None
            target = copied[var.index]
            bounds.append((target, target.LB, target.UB))
            target.LB = target.UB = selected
        # A GFP driver's independently chosen duties can conflict. Keep only
        # locomotive choices; let the copy choose a compatible crew and prefix.
        repair.NumStart = 1
        repair.Params.StartNumber = 0
        if start_values is not None:
            repair.setAttr("Start", copied, start_values)
        else:
            repair.setAttr("Start", copied, [GRB.UNDEFINED] * len(copied))
            for keys in by_loco.values():
                copied[rmp.z[keys[0]].index].Start = 1.0
        repair.update()
        remaining = time_budget_s - (monotonic() - started)
        if remaining < 0.5:
            print("  Crew-prefix repair skipped: preparation exhausted its budget")
            return None
        repair.Params.TimeLimit = remaining
        repair.optimize()
        if not repair.SolCount:
            print(f"  Crew-prefix repair: no incumbent (status {repair.Status}); releasing routes")
            return None
        values = [
            round(var.X) if var.VType != GRB.CONTINUOUS else var.X for var in copied
        ]
        cancellations = sum(values[var.index] > 0.5 for var in rmp.p.values())
        print(
            f"  Crew-prefix repair: {cancellations} cancellations with "
            f"{len(by_loco)} GFP locomotive choices; releasing routes for joint repair"
        )
        return values
    finally:
        for var, lower, upper in bounds:
            var.LB, var.UB = lower, upper
        repair.update()


def _publish_exact(model, exact, started):
    """Install an already validated exact GFP start on the final model."""
    values, cancellations, _ = exact
    _install_start(model, values)
    objective = sum(var.Obj * values[var.index] for var in model.getVars())
    print(
        f"  Verified compact MIP start: {cancellations} cancellations, "
        f"objective {objective:,.1f}, {monotonic() - started:.1f}s (exact GFP)"
    )
    return {"cancellations": cancellations, "objective": objective}


def repair_compact_start(rmp, candidates, time_budget_s, *, crew_aware=False, exact_gfp=False):
    """Minimize cancellations on a copy, optionally crewing GFP prefixes first.

    With ``exact_gfp`` the best GFP pass is evaluated exactly in the master,
    validated, and kept as a fallback and as the crew repair's starting point."""
    started = monotonic()
    deadline = started + time_budget_s
    if time_budget_s < 1:
        print("  Compact start repair skipped: no remaining budget")
        return None
    model = rmp.m
    model.update()
    repair = model.copy()
    try:
        copied = repair.getVars()
        cancel_indices = {var.index for var in rmp.p.values()}
        repair.setAttr("Obj", copied, [
            float(index in cancel_indices) for index in range(len(copied))
        ])
        repair.Params.OutputFlag = 0
        repair.Params.WorkLimit = GRB.INFINITY
        repair.Params.MIPFocus = 1
        repair.Params.Heuristics = 0.5
        repair.Params.NoRelHeurTime = 0
        repair.Params.MIPGap = 0
        repair.Params.StartNodeLimit = 0
        # Partial GFP routes may lack a crew for a leading deadhead. Do not
        # spend the budget validating each one as a purported complete plan.
        repair.NumStart = model.NumStart + min(2, len(candidates))
        original_vars = model.getVars()
        for slot in range(model.NumStart):
            if monotonic() >= deadline:
                print("  Compact start repair skipped: start transfer exhausted its budget")
                return None
            model.Params.StartNumber = slot
            repair.Params.StartNumber = slot
            repair.setAttr("Start", copied, model.getAttr("Start", original_vars))
        productive = {str(token) for token in rmp.p}
        ranked = sorted(candidates, key=lambda candidate: -len({
            str(token) for key in candidate["z"]
            for token in rmp.loco_col_trips[key] if str(token) in productive
        }))
        for slot, candidate in enumerate(ranked[:2], model.NumStart):
            if monotonic() >= deadline:
                print("  Compact start repair skipped: GFP start transfer exhausted its budget")
                return None
            repair.Params.StartNumber = slot
            repair.setAttr("Start", copied, [GRB.UNDEFINED] * len(copied))
            for columns, label in ((rmp.z, "z"), (rmp.y, "y")):
                by_resource = defaultdict(list)
                for key in candidate[label]:
                    if key in columns and columns[key].UB > 0.5:
                        by_resource[key[0]].append(key)
                for keys in by_resource.values():
                    if len(keys) == 1:
                        copied[columns[keys[0]].index].Start = 1.0
        model.Params.StartNumber = 0
        exact = None
        if exact_gfp and candidates:
            exact = exact_gfp_start(rmp, candidates, deadline)
        remaining = deadline - monotonic()
        if remaining < 1:
            print("  Compact start repair skipped: preparation exhausted its budget")
            return None if exact is None else _publish_exact(model, exact, started)
        # Validation walks all original rows, so reserve a quarter of the
        # total budget instead of giving all remaining time to optimize().
        solve_budget = remaining - max(0.25 * time_budget_s, 0.5)
        if solve_budget < 0.5:
            print("  Compact start repair skipped: insufficient validation reserve")
            return None if exact is None else _publish_exact(model, exact, started)
        crew_values = None
        if crew_aware and ranked:
            # Crew the exact plan's own routes, starting from its verified values.
            crew_values = _crew_prefix_start(
                rmp, repair, ranked[0] if exact is None else exact[2],
                min(10.0, 0.35 * solve_budget),
                start_values=None if exact is None else exact[0],
            )
            if crew_values is not None:
                _install_start(repair, crew_values)
            solve_budget = deadline - monotonic() - max(0.25 * time_budget_s, 0.5)
        if exact is not None:
            _install_start(repair, exact[0])
        if solve_budget >= 0.5:
            repair.Params.TimeLimit = solve_budget
            repair.optimize()
        else:
            print("  Compact joint repair skipped: preserving validation time reserve")
        values = None
        if repair.SolCount:
            values = [
                round(var.X) if var.VType != GRB.CONTINUOUS else var.X for var in copied
            ]

        def rank(solution):
            return (
                sum(solution[index] > 0.5 for index in cancel_indices),
                sum(var.Obj * solution[var.index] for var in original_vars),
            )
        if crew_values is not None:
            if values is None or rank(crew_values) < rank(values):
                values = crew_values
        if exact is not None and (values is None or rank(exact[0]) <= rank(values)):
            return _publish_exact(model, exact, started)
        if values is None:
            print(f"  Compact start repair: no incumbent (status {repair.Status}); keeping existing starts")
            return None
        try:
            _check_values(model, values, deadline=deadline)
        except TimeoutError as error:
            if exact is not None:
                print(f"  Compact start repair: {error}; using the exact GFP start")
                return _publish_exact(model, exact, started)
            print(f"  Compact start repair: {error}; keeping existing starts")
            return None
        _install_start(model, values)
        cancellations = sum(values[index] > 0.5 for index in cancel_indices)
        objective = sum(var.Obj * values[var.index] for var in original_vars)
        print(
            f"  Verified compact MIP start: {cancellations} cancellations, "
            f"objective {objective:,.1f}, {monotonic() - started:.1f}s"
        )
        return {"cancellations": cancellations, "objective": objective}
    finally:
        model.Params.StartNumber = 0
        repair.dispose()
        elapsed = monotonic() - started
        print("  Compact MIP start repair timings: " + json.dumps({
            "budget_s": time_budget_s, "total_s": elapsed,
            "overrun_s": max(0.0, elapsed - time_budget_s),
        }, sort_keys=True))


def _candidate_values(rmp, candidate, allowed_z):
    """Reconstruct GFP choices before checking joint coverage."""
    model = rmp.m
    values = [0.0] * model.NumVars
    by_loco = defaultdict(list)
    for key, var in rmp.z.items():
        if var.UB > 0.5 and key in allowed_z:
            by_loco[key[0]].append(key)
    for keys in by_loco.values():
        selected = [key for key in keys if key in candidate["z"]]
        if len(selected) > 1:
            raise ValueError("GFP candidate selects multiple routes for one locomotive")
        key = selected[0] if selected else min(keys, key=lambda k: rmp.z[k].Obj)
        values[rmp.z[key].index] = 1.0
    for key in candidate["y"]:
        values[rmp.y[key].index] = 1.0
    activated = set()
    for key in candidate["z"]:
        for pos, token in enumerate(rmp.loco_col_trips[key]):
            values[rmp.a[key[0], key[1], pos].index] = 1.0
            activated.add(str(token))
    for token, var in rmp.p.items():
        values[var.index] = float(str(token) not in activated)
    for key in _pax_link_conflicts(rmp, candidate["y"], values):
        values[rmp.y[key].index] = 0.0
    return values


def _candidate_start(rmp, candidate, allowed_z):
    """Reconstruct and validate the matched GFP plan."""
    values = _candidate_values(rmp, candidate, allowed_z)
    _check_values(rmp.m, values)
    return values


def _validated_values(model):
    """Return a rounded incumbent only when every original row remains feasible."""
    if not model.SolCount:
        return None
    values = [
        round(var.X) if var.VType != GRB.CONTINUOUS else var.X
        for var in model.getVars()
    ]
    _check_values(model, values)
    return values


def _install_start(model, values):
    slot = model.NumStart
    model.NumStart = slot + 1
    model.Params.StartNumber = slot
    model.setAttr("Start", model.getVars(), values)
    model.update()
    model.Params.StartNumber = 0


def crew_alternatives(rmp, z_keys, y_lp, *, per_token=2, distinct_drivers=False):
    """Keep actual crew coverage for productive and implicit/explicit DH rows."""
    if per_token < 1:
        raise ValueError("Crew alternatives per token must be positive")
    y_by_index = {var.index: key for key, var in rmp.y.items()}
    required_tokens = {
        token for key in z_keys for token in rmp.loco_col_trips.get(key, ())
    }
    keep = set()
    for token in required_tokens:
        constraint = rmp.coupling.get(token)
        if constraint is None:
            continue
        row = rmp.m.getRow(constraint)
        options = []
        for i in range(row.size()):
            var = row.getVar(i)
            key = y_by_index.get(var.index)
            if key is not None and row.getCoeff(i) < 0 and var.UB > 0.5:
                options.append((y_lp.get(key, 0.0), key))
        options.sort(key=lambda item: (-item[0], str(item[1])))
        selected = set()
        count = 0
        for _, key in options:
            if distinct_drivers and key[0] in selected:
                continue
            keep.add(key)
            selected.add(key[0])
            count += 1
            if count >= per_token:
                break
    return keep


def cancellation_lp_audit(rmp, time_budget_s, label, upper_bounds=None):
    """Measure a cancellation-only relaxation on a disposable model.

    ``upper_bounds`` maps variable indices to bounds applied only to the copy,
    e.g. to lift temporary pricing bans that do not remove columns from the pool.
    """
    started = monotonic()
    result = {"status": None, "bound": None}
    if time_budget_s < 0.1:
        print(f"  Pool audit {label}: skipped, insufficient remaining time")
        return result
    rmp.m.update()
    cancellation_indices = {var.index for var in rmp.p.values()}
    relaxed = rmp.m.relax()
    try:
        if upper_bounds:
            copied = relaxed.getVars()
            for index, bound in upper_bounds.items():
                copied[index].UB = bound
        relaxed.Params.OutputFlag = 0
        relaxed.Params.TimeLimit = max(0.0, time_budget_s - (monotonic() - started))
        relaxed.Params.WorkLimit = GRB.INFINITY
        relaxed.setAttr("Obj", relaxed.getVars(), [
            float(var.index in cancellation_indices) for var in relaxed.getVars()
        ])
        relaxed.ModelSense = GRB.MINIMIZE
        relaxed.optimize()
        result["status"] = relaxed.Status
        if relaxed.Status == GRB.OPTIMAL:
            result["bound"] = float(relaxed.ObjVal)
        print(f"  Pool audit {label}: status {result['status']}, "
              f"cancellation LP bound {result['bound']}, "
              f"{monotonic() - started:.1f}s (unavailable unless optimal)")
        return result
    finally:
        relaxed.dispose()


def summarize_bound_trace(trace):
    """Summarize per-round cancellation LP bounds; unavailable bounds are skipped."""
    bounds = [entry["bound"] for entry in trace if entry.get("bound") is not None]
    return {
        "lp_bound_rounds": len(trace),
        "lp_bound_first": bounds[0] if bounds else None,
        "lp_bound_last": bounds[-1] if bounds else None,
        "lp_bound_min": min(bounds) if bounds else None,
    }


def focused_pricing_batch(columns, targets, limit):
    """Bound admission, preferring canceled-trip overlap then reduced cost."""
    ranked = sorted(
        ((resource, path, score) for resource, entries in columns.items()
         for path, score in entries),
        key=lambda item: (-len(targets.intersection(map(str, item[1]))),
                          item[2], len(item[1]), str(item[0]), tuple(map(str, item[1]))),
    )
    selected = defaultdict(list)
    for resource, path, score in ranked[:limit]:
        selected[resource].append((path, score))
    return selected


def pricing_protection(rmp, candidates, z_lp, y_lp, productive, canceled, materialize):
    """Protect bounded route options, GFP paths, and their actual crew support."""
    def signature(path):
        return tuple(str(t) for t in path if not str(t).startswith("wait_"))

    gfp_z = {(loco, signature(materialize(loco, path))) for candidate in candidates
             for loco, path in candidate["locos"].items()}
    gfp_y = {(driver, tuple(map(str, path))) for candidate in candidates
             for driver, paths in candidate["drivers"].items() for path in paths}
    protected_z = {key for key, path in rmp.loco_col_trips.items()
                   if (key[0], signature(path)) in gfp_z or z_lp.get(key, 0) > 1e-7}
    protected_y = {key for key, path in rmp.drv_col_trips.items()
                   if (key[0], tuple(map(str, path))) in gfp_y or y_lp.get(key, 0) > 1e-7}
    keep_z = compact_column_keys(
        rmp.z, z_lp, rmp.loco_col_trips, protected_z, productive, canceled, 2,
    )
    keep_y = compact_column_keys(
        rmp.y, y_lp, rmp.drv_col_trips, protected_y, productive, canceled, 2,
    )
    keep_y.update(crew_alternatives(rmp, keep_z, y_lp))
    return keep_z, keep_y


def solve_cancellation_first_main(rmp, time_budget_s):
    """Load a verified repair start, then spend the main budget on cancellations."""
    if time_budget_s < 2:
        print("  Cancellation-first main skipped: insufficient remaining time")
        return False
    started = monotonic()
    model = rmp.m
    settings = {name: model.getParamInfo(name)[2] for name in (
        "TimeLimit", "SolutionLimit", "NoRelHeurTime", "MIPFocus", "WorkLimit",
    )}
    try:
        model.Params.SolutionLimit = 1
        model.Params.NoRelHeurTime = 0
        model.Params.MIPFocus = 1
        model.Params.WorkLimit = GRB.INFINITY
        model.Params.TimeLimit = min(3.0, 0.1 * time_budget_s)
        print(f"  Cancellation-first main: loading incumbent ({model.Params.TimeLimit:.1f}s)")
        model.optimize()
        if not model.SolCount:
            print("  Cancellation-first main: no seed incumbent; weighted fallback required")
            return False
        polish_incumbent(
            rmp, {}, {}, max(0.0, time_budget_s - (monotonic() - started)),
            global_search=True,
        )
        return True
    finally:
        if rmp.m is model:
            for name, value in settings.items():
                model.setParam(name, value)


def improve_joint_neighborhoods(rmp, repair, values, z_lp, y_lp, time_budget_s, *,
                                cancellation_first=False, adaptive=False,
                                target_trips=None):
    """Release cancellation-related resources on a copy, fixing the rest."""
    started = monotonic()
    model = rmp.m
    variables = model.getVars()
    copied = repair.getVars()
    bounds = [(var.LB, var.UB) for var in variables]
    objective = [var.Obj for var in variables]
    best = list(values)
    deadline = started + time_budget_s if cancellation_first else None
    _check_values(model, best, deadline=deadline)
    best_obj = sum(cost * value for cost, value in zip(objective, best))
    cancel_indices = {var.index for var in rmp.p.values()}
    best_cancels = sum(best[index] > 0.5 for index in cancel_indices)
    iterations = 8 if cancellation_first else 4
    if cancellation_first:
        repair.setAttr("Obj", copied, [
            float(index in cancel_indices) for index in range(len(copied))
        ])
    routes_by_trip = defaultdict(set)
    for key, path in rmp.loco_col_trips.items():
        if rmp.z[key].UB > 0.5:
            for token in path:
                routes_by_trip[str(token)].add(key)
    y_by_index = {var.index: key for key, var in rmp.y.items()}
    coupling_by_token = {str(token): row for token, row in rmp.coupling.items()}
    repair.Params.NoRelHeurTime = 0
    repair.Params.WorkLimit = GRB.INFINITY
    repair.Params.Method = 2
    repair.Params.NodeMethod = 2
    repair.Params.MIPGap = 0
    repair.Params.SolutionLimit = GRB.MAXINT
    stalls = 0
    target_offset = 0
    preferred = set(target_trips or ())
    for iteration in range(iterations):
        if time_budget_s - (monotonic() - started) < 1.0:
            break
        canceled = sorted(
            (str(token) for token, var in rmp.p.items()
             if best[var.index] > 0.5 and routes_by_trip.get(str(token))),
            key=lambda token: (token not in preferred, token),
        )
        if not canceled:
            print("  Joint neighborhoods: no remaining cancellations with route alternatives")
            break
        level = min(stalls, 2) if adaptive else 0
        loco_limit, neighbor_limit, driver_limit = (
            ((4, 2, 60), (8, 4, 100), (14, 6, 160))[level]
        )
        offset = (target_offset if adaptive else iteration * 8) % len(canceled)
        target_count = min(8, len(canceled))
        targets = set((canceled + canceled)[offset:offset + target_count])
        loco_scores = defaultdict(float)
        for token in targets:
            for key in routes_by_trip[token]:
                loco_scores[key[0]] += 1.0 + z_lp.get(key, 0.0)
        free_locos = set(sorted(
            loco_scores, key=lambda loco: (-loco_scores[loco], str(loco))
        )[:loco_limit])
        required = {
            str(token) for key, path in rmp.loco_col_trips.items()
            if key[0] in free_locos for token in path
        }
        # Include current owners of overlapping trips so routes can exchange work.
        neighbors = defaultdict(int)
        for key, var in rmp.a.items():
            if best[var.index] > 0.5 and key[0] not in free_locos:
                if str(rmp.loco_col_trips[key[0], key[1]][key[2]]) in required:
                    neighbors[key[0]] += 1
        free_locos.update(sorted(
            neighbors, key=lambda loco: (-neighbors[loco], str(loco))
        )[:neighbor_limit])
        required.update(
            str(token) for key, path in rmp.loco_col_trips.items()
            if key[0] in free_locos for token in path
        )
        driver_scores = defaultdict(float)
        for token in sorted(required):
            constraint = coupling_by_token.get(token)
            if constraint is None:
                continue
            row = model.getRow(constraint)
            for i in range(row.size()):
                var = row.getVar(i)
                key = y_by_index.get(var.index)
                if key is not None and row.getCoeff(i) < 0 and var.UB > 0.5:
                    driver_scores[key[0]] += (
                        (100 if token in targets else 1)
                        + 10 * best[var.index] + y_lp.get(key, 0.0)
                    )
        free_drivers = set(sorted(
            driver_scores, key=lambda driver: (-driver_scores[driver], str(driver))
        )[:driver_limit])
        if adaptive:
            print(
                f"  Adaptive neighborhood {iteration + 1}: level {level}, "
                f"{len(free_locos)} locos, {len(free_drivers)} drivers, "
                f"{len(targets)} target trips"
            )
        for var, (lower, upper) in zip(copied, bounds):
            var.LB, var.UB = lower, upper
        for columns, free in ((rmp.z, free_locos), (rmp.y, free_drivers),
                              (rmp.a, free_locos)):
            for key, var in columns.items():
                if key[0] not in free:
                    copied[var.index].LB = best[var.index]
                    copied[var.index].UB = best[var.index]
        repair.NumStart = 1
        repair.Params.StartNumber = 0
        repair.setAttr("Start", copied, best)
        repair.update()
        remaining = time_budget_s - (monotonic() - started)
        if remaining < 1.0:
            print("  Joint neighborhoods: preparation exhausted remaining repair budget")
            break
        repair.Params.TimeLimit = min(
            8.0 if cancellation_first else 6.0,
            remaining / (iterations - iteration),
        )
        repair.optimize()
        if cancellation_first:
            if not repair.SolCount:
                candidate = None
            else:
                candidate = [
                    round(var.X) if var.VType != GRB.CONTINUOUS else var.X
                    for var in copied
                ]
                _check_values(model, candidate, deadline=deadline)
        else:
            candidate = _validated_values(repair)
        if candidate is None:
            print(f"  Joint neighborhood {iteration + 1}: no incumbent (status {repair.Status})")
            stalls += 1
            if adaptive and level == 2:
                target_offset += target_count
            continue
        if not cancellation_first:
            _check_values(model, candidate)
        candidate_obj = sum(cost * value for cost, value in zip(objective, candidate))
        cancellations = sum(candidate[index] > 0.5 for index in cancel_indices)
        improved = (
            (cancellations, candidate_obj) < (best_cancels, best_obj)
            if cancellation_first else
            candidate_obj < best_obj - max(1e-6, abs(best_obj) * 1e-9)
        )
        if improved:
            print(
                f"  Joint neighborhood {iteration + 1}: {best_obj:,.1f} -> "
                f"{candidate_obj:,.1f}, {cancellations} cancellations "
                f"({len(free_locos)} locos, {len(free_drivers)} drivers)"
            )
            best, best_obj, best_cancels = candidate, candidate_obj, cancellations
            stalls = 0
            if adaptive:
                target_offset += target_count
        else:
            print(
                f"  Joint neighborhood {iteration + 1}: no improvement "
                f"({len(free_locos)} locos, {len(free_drivers)} drivers)"
            )
            stalls += 1
            if adaptive and level == 2:
                target_offset += target_count
    return best


def _master_handles(rmp, model):
    variables, rows = model.getVars(), model.getConstrs()
    updates = {}
    for name in ("p", "z", "y", "a"):
        updates[name] = {
            key: variables[var.index] for key, var in getattr(rmp, name).items()
        }
    for name in ("coupling", "loco_sel", "drv_sel", "cancel_cstr"):
        if hasattr(rmp, name):
            updates[name] = {
                key: rows[row.index] for key, row in getattr(rmp, name).items()
            }
    for name, handles in (("chain_cstr", rows), ("_ycov", variables),
                          ("_paircov", variables)):
        if hasattr(rmp, name):
            updates[name] = defaultdict(list, {
                key: [handles[item.index] for item in items if 0 <= item.index < len(handles)]
                for key, items in getattr(rmp, name).items()
            })
    return updates


def _clone_master(rmp):
    """Isolate column admission and all mutable master indexes from the incumbent."""
    cloned = copy(rmp)
    cloned.m = rmp.m.copy()
    cloned.__dict__.update(_master_handles(rmp, cloned.m))
    for name in (
        "loco_col_trips", "drv_col_trips", "loco_col_count", "drv_col_count",
        "loco_col_sigs", "drv_col_sigs", "_z_zero", "_y_zero",
    ):
        if hasattr(rmp, name):
            setattr(cloned, name, deepcopy(getattr(rmp, name)))
    return cloned


def diagnose_cancellations(rmp, values):
    """Classify retained-pool gaps, not inherent physical infeasibility."""
    canceled = {str(t) for t, var in rmp.p.items() if values[var.index] > 0.5}
    driver_indices = {var.index for var in rmp.y.values() if var.UB > 0.5}
    uncrewed = set()
    for token, row in rmp.coupling.items():
        expression = rmp.m.getRow(row)
        if not any(
            expression.getCoeff(i) < 0 and expression.getVar(i).index in driver_indices
            for i in range(expression.size())
        ):
            uncrewed.add(str(token))
    routes, crewable = set(), set()
    for key, path in rmp.loco_col_trips.items():
        if rmp.z[key].UB < 0.5:
            continue
        prefix_has_crew = True
        for token in path:
            token = str(token)
            prefix_has_crew = prefix_has_crew and token not in uncrewed
            if token in canceled:
                routes.add(token)
                if prefix_has_crew:
                    crewable.add(token)
    result = {
        "no_retained_route": sorted(canceled - routes),
        "no_prefix_crew_option": sorted(routes - crewable),
        "joint_assignment_conflict": sorted(crewable),
    }
    print("  Cancellation pool diagnosis: " + json.dumps(
        {name: len(trips) for name, trips in result.items()}, sort_keys=True,
    ))
    return result


def resume_incumbent(rmp, time_budget_s):
    """Return unused polish time to a full-bound solve without losing the incumbent."""
    model = rmp.m
    if time_budget_s < 2 or not model.SolCount:
        print("  Incumbent resume skipped: no incumbent or insufficient remaining time")
        return False
    started = monotonic()
    deadline = started + time_budget_s
    variables = model.getVars()
    initial = [round(v.X) if v.VType != GRB.CONTINUOUS else v.X for v in variables]
    cancel_indices = {v.index for v in rmp.p.values()}
    cancellations = sum(initial[index] > 0.5 for index in cancel_indices)
    resumed = model.copy()
    try:
        from gurobipy import quicksum

        copied = resumed.getVars()
        resumed.addConstr(
            quicksum(copied[index] for index in cancel_indices) <= cancellations,
            name="recovery_resume_cancellation_cap",
        )
        resumed.Params.OutputFlag = 0
        resumed.Params.NoRelHeurTime = 0
        resumed.Params.SolutionLimit = GRB.MAXINT
        resumed.Params.WorkLimit = GRB.INFINITY
        resumed.NumStart = 0
        _install_start(resumed, initial)
        remaining = deadline - monotonic()
        if remaining < 2:
            print("  Incumbent resume skipped: preparation exhausted its budget")
            return False
        resumed.Params.TimeLimit = max(0.1, remaining - max(1.0, 0.2 * time_budget_s))
        print(f"  Incumbent resume: {resumed.Params.TimeLimit:.1f}s solver budget")
        resumed.optimize()
        if not resumed.SolCount:
            print("  Incumbent resume: no incumbent; retaining original")
            return False
        values = [round(v.X) if v.VType != GRB.CONTINUOUS else v.X for v in copied]
        try:
            _check_values(model, values, deadline=deadline)
        except TimeoutError as error:
            print(f"  Incumbent resume: {error}; retaining original")
            return False
        new_cancels = sum(values[index] > 0.5 for index in cancel_indices)
        objective = sum(v.Obj * values[v.index] for v in variables)
        initial_obj = sum(v.Obj * initial[v.index] for v in variables)
        if (new_cancels, objective) >= (cancellations, initial_obj):
            print("  Incumbent resume: no improvement; retaining original")
            return False
        updates = _master_handles(rmp, resumed)
        rmp.__dict__.update(updates)
        rmp.m = resumed
        resumed = None
        model.dispose()
        print(f"  Incumbent resume verified: {cancellations} -> {new_cancels} cancellations")
        return True
    finally:
        if resumed is not None:
            resumed.dispose()
        print(f"  Incumbent resume elapsed: {monotonic() - started:.1f}s")


def improve_global_cancellations(rmp, repair, values, time_budget_s):
    """Solve the expanded pool without resource fixing, then refine cost."""
    if time_budget_s < 1:
        print("  Global recovery skipped: insufficient solve time")
        return list(values)
    started = monotonic()
    deadline = started + time_budget_s
    variables = rmp.m.getVars()
    copied = repair.getVars()
    cancel_indices = {var.index for var in rmp.p.values()}
    objective = [var.Obj for var in variables]

    def rank(candidate):
        return (sum(candidate[i] > 0.5 for i in cancel_indices),
                sum(cost * value for cost, value in zip(objective, candidate)))

    best = list(values)
    _check_values(rmp.m, best, deadline=deadline)
    repair.Params.OutputFlag = 0
    repair.Params.NoRelHeurTime = 0
    repair.Params.WorkLimit = GRB.INFINITY
    repair.Params.SolutionLimit = GRB.MAXINT
    repair.Params.MIPGap = 0
    repair.Params.MIPFocus = 1
    from gurobipy import quicksum

    cap = repair.addConstr(
        quicksum(copied[i] for i in cancel_indices) <= rank(best)[0],
        name="global_recovery_cancellation_cap",
    )
    for stage in ("cancellations", "cost"):
        remaining = deadline - monotonic()
        if remaining < 1:
            break
        repair.setAttr("Obj", copied, [
            float(i in cancel_indices) if stage == "cancellations" else objective[i]
            for i in range(len(copied))
        ])
        cap.RHS = rank(best)[0]
        repair.NumStart = 0
        _install_start(repair, best)
        validation_reserve = max(0.5, 0.15 * time_budget_s)
        if remaining <= validation_reserve:
            print(f"  Global recovery {stage}: preserving candidate validation time")
            break
        repair.Params.TimeLimit = (
            (remaining - validation_reserve) * (0.75 if stage == "cancellations" else 1.0)
        )
        print(f"  Global recovery {stage}: {repair.Params.TimeLimit:.1f}s, "
              f"cap {rank(best)[0]}, no resource fixing")
        repair.optimize()
        print(
            f"  Global recovery {stage} solve: status {repair.Status}, "
            f"{repair.SolCount} solutions, bound {repair.ObjBound:.3f}, "
            f"{repair.Runtime:.1f}s"
        )
        if repair.SolCount:
            candidate = [round(v.X) if v.VType != GRB.CONTINUOUS else v.X for v in copied]
            try:
                _check_values(rmp.m, candidate, deadline=deadline)
            except TimeoutError as error:
                print(f"  Global recovery {stage}: {error}; "
                      f"retaining last validated candidate ({rank(best)[0]} cancellations)")
                break
            if rank(candidate) < rank(best):
                best = candidate
        print(f"  Global recovery {stage} best: {rank(best)[0]} cancellations")
    return best


def polish_incumbent(rmp, z_lp, y_lp, time_budget_s, *, adaptive=False,
                     regenerate=None, global_search=False):
    """Try cancellation-first neighborhoods; retain the original on failed transfer."""
    started = monotonic()
    model = rmp.m
    if time_budget_s < 2 or not model.SolCount:
        print("  Incumbent polish skipped: no incumbent or insufficient time")
        return False
    deadline = started + time_budget_s
    variables = model.getVars()
    initial = [
        round(var.X) if var.VType != GRB.CONTINUOUS else var.X for var in variables
    ]
    cancel_indices = {var.index for var in rmp.p.values()}
    print(
        f"  Incumbent polish starting: {sum(initial[index] > 0.5 for index in cancel_indices)} "
        f"cancellations, main objective {model.ObjVal:,.1f}, "
        f"main bound {model.ObjBound:,.1f}, {time_budget_s:.1f}s budget"
    )

    def rank(values):
        return (
            sum(values[index] > 0.5 for index in cancel_indices),
            sum(var.Obj * values[var.index] for var in variables),
        )

    working = None
    repair = None
    publication = None
    targets = None
    try:
        if regenerate is not None:
            diagnosis = diagnose_cancellations(rmp, initial)
            targets = (
                diagnosis["no_retained_route"] + diagnosis["no_prefix_crew_option"]
                + diagnosis["joint_assignment_conflict"]
            )[:32]
            working = _clone_master(rmp)
            regenerate(working, set(targets), min(10.0, 0.2 * time_budget_s))
            working.m.update()
            # New columns start unused. Cancellation/prefix rows are unchanged
            # for old assignments; validate rather than assuming this extension.
            initial.extend([0.0] * (working.m.NumVars - len(initial)))
            model = working.m
            variables = model.getVars()
            try:
                _check_values(model, initial, deadline=deadline)
            except TimeoutError as error:
                print(f"  Recovery regeneration: {error}; retaining original incumbent")
                return False
        active = working if working is not None else rmp
        repair = model.copy()
        repair.Params.OutputFlag = 0
        # Keep a separate unrestricted model for publication. Its bound is not
        # the bound from a neighborhood with most resources fixed.
        publication_reserve = max(1.0, 0.2 * time_budget_s)
        try:
            solve_budget = max(0.0, deadline - monotonic() - publication_reserve)
            if global_search:
                best = improve_global_cancellations(active, repair, initial, solve_budget)
            else:
                best = improve_joint_neighborhoods(
                    active, repair, initial, z_lp, y_lp, solve_budget,
                    cancellation_first=True, adaptive=adaptive, target_trips=targets,
                )
        except TimeoutError as error:
            print(f"  Incumbent polish: {error}; retaining original incumbent")
            return False
        if rank(best) >= rank(initial):
            print("  Incumbent polish: no improvement; retaining original incumbent")
            return False
        remaining = deadline - monotonic()
        if remaining < 1:
            print("  Incumbent polish: no publication time; retaining original incumbent")
            return False
        publication = model.copy()
        if global_search:
            from gurobipy import quicksum

            published_vars = publication.getVars()
            publication.addConstr(
                quicksum(published_vars[i] for i in cancel_indices) <= rank(best)[0],
                name="global_publication_cancellation_cap",
            )
        publication.Params.OutputFlag = 0
        publication.Params.WorkLimit = GRB.INFINITY
        publication.Params.NoRelHeurTime = 0
        publication.Params.SolutionLimit = 1
        publication.Params.TimeLimit = max(0.1, remaining * 0.5)
        publication.NumStart = 0
        _install_start(publication, best)
        publication.optimize()
        if not publication.SolCount:
            print("  Incumbent polish: publication has no incumbent; retaining original")
            return False
        published = [
            round(var.X) if var.VType != GRB.CONTINUOUS else var.X
            for var in publication.getVars()
        ]
        try:
            _check_values(model, published, deadline=deadline)
        except TimeoutError as error:
            print(f"  Incumbent polish: {error}; retaining original incumbent")
            return False
        if rank(published) >= rank(initial):
            print("  Incumbent polish: transferred solution did not improve; retaining original")
            return False
        # Export reads both master variables and coupling-row handles. Rebind
        # every stored master handle before disposing the original model.
        updates = _master_handles(active, publication)
        if working is not None:
            for name in (
                "loco_col_trips", "drv_col_trips", "loco_col_count", "drv_col_count",
                "loco_col_sigs", "drv_col_sigs", "_z_zero", "_y_zero",
            ):
                if hasattr(working, name):
                    updates[name] = getattr(working, name)
        before, after = rank(initial), rank(published)
        previous = rmp.m
        rmp.__dict__.update(updates)
        rmp.m = publication
        publication = None
        previous.dispose()
        print(f"  Incumbent polish verified: {before[0]} -> {after[0]} cancellations")
        return True
    finally:
        if repair is not None:
            repair.dispose()
        if working is not None:
            working.m.dispose()
        if publication is not None:
            publication.dispose()
        print("  Incumbent polish timings: " + json.dumps({
            "budget_s": time_budget_s, "total_s": monotonic() - started,
        }, sort_keys=True))


def complete_gfp_crew(rmp, repair, candidate, allowed_z, time_budget_s):
    """Keep GFP locomotive coverage fixed while solving driver choices jointly."""
    started = monotonic()
    if time_budget_s < 1:
        print("  GFP crew completion skipped: no repair budget remaining")
        return None
    values = _candidate_values(rmp, candidate, allowed_z)
    copied = repair.getVars()
    bounds = [(var.LB, var.UB) for var in copied]
    # Do not apply the selected GFP duties: they can conflict or lack DH coverage.
    for var in rmp.y.values():
        values[var.index] = GRB.UNDEFINED
    try:
        for columns in (rmp.z, rmp.a, rmp.p):
            for var in columns.values():
                selected = values[var.index]
                lower, upper = bounds[var.index]
                if selected < lower or selected > upper:
                    print(f"  GFP crew completion skipped: fixed choice outside bounds ({var.VarName})")
                    return None
                copied[var.index].LB = selected
                copied[var.index].UB = selected
        # Use a separate start slot so failed completion does not replace fallbacks.
        _install_start(repair, values)
        remaining = time_budget_s - (monotonic() - started)
        if remaining < 1:
            print("  GFP crew completion skipped: preparation exhausted its budget")
            return None
        repair.Params.TimeLimit = remaining
        repair.Params.NoRelHeurTime = 0
        repair.optimize()
        complete = _validated_values(repair)
        if complete is None:
            print(
                f"  GFP crew completion: no feasible completion (status {repair.Status}); "
                "falling back to joint route repair"
            )
            return None
        _check_values(rmp.m, complete)
        cancellations = sum(complete[var.index] > 0.5 for var in rmp.p.values())
        print(f"  GFP crew completion: verified fixed-plan start, {cancellations} cancellations")
        _install_start(rmp.m, complete)
        _install_start(repair, complete)
        return complete
    finally:
        for var, (lower, upper) in zip(copied, bounds):
            var.LB, var.UB = lower, upper
        repair.update()


def prepare_gfp_crews(rmp, candidate, price_duties, time_budget_s):
    """Complete against all retained duties, then price elastic coverage conflicts."""
    started = monotonic()

    def remaining():
        return max(0.0, time_budget_s - (monotonic() - started))

    if remaining() < 1:
        print("  Full-pool GFP crew preparation skipped: no remaining budget")
        return None, set()
    rmp.m.update()
    allowed_z = set(rmp.z)
    fixed = _candidate_values(rmp, candidate, allowed_z)
    repair = rmp.m.copy()
    try:
        repair.Params.OutputFlag = 0
        repair.Params.WorkLimit = GRB.INFINITY
        print(f"  Full-pool GFP crew completion: {len(rmp.y):,} retained duties")
        complete = complete_gfp_crew(
            rmp, repair, candidate, allowed_z, min(3.0, remaining())
        )
    finally:
        repair.dispose()
    if complete is not None or price_duties is None or remaining() < 2:
        return complete, set()

    # An elastic fixed-plan LP exposes competing duties without an expensive IIS.
    # Its duals guide generation; they are not a bound for the original objective.
    diagnostic = rmp.m.copy()
    try:
        diagnostic.Params.OutputFlag = 0
        diagnostic.Params.WorkLimit = GRB.INFINITY
        diagnostic.Params.NoRelHeurTime = 0
        diagnostic.Params.Method = 1
        variables = diagnostic.getVars()
        for var in variables:
            var.VType = GRB.CONTINUOUS
            var.Obj = 0
        for columns in (rmp.z, rmp.a, rmp.p):
            for var in columns.values():
                variables[var.index].LB = fixed[var.index]
                variables[var.index].UB = fixed[var.index]
        constraints = diagnostic.getConstrs()
        slacks = {}
        for token, row in rmp.coupling.items():
            slack = diagnostic.addVar(lb=0, obj=10000, name=f"crew_shortage_{token}")
            diagnostic.chgCoeff(constraints[row.index], slack, -1)
            slacks[token] = slack
        diagnostic.update()
        if remaining() < 1:
            print("  GFP crew conflict diagnosis skipped: preparation exhausted budget")
            return None, set()
        diagnostic.Params.TimeLimit = min(2.0, remaining())
        diagnostic.optimize()
        if diagnostic.Status != GRB.OPTIMAL:
            print(f"  GFP crew conflict LP unfinished (status {diagnostic.Status}); using joint repair")
            return None, set()
        conflicts = {token for token, var in slacks.items() if var.X > 1e-5}
        if not conflicts:
            print("  GFP crew conflict LP has no shortage; integer conflicts left to joint repair")
            return None, set()
        dual_coupling = {
            token: constraints[row.index].Pi for token, row in rmp.coupling.items()
        }
        dual_drivers = {
            driver: constraints[row.index].Pi for driver, row in rmp.drv_sel.items()
        }
        print(
            f"  GFP crew conflict LP: {len(conflicts)} shortage rows "
            f"({sum(str(token).startswith('dh_') for token in conflicts)} deadheads)"
        )
    finally:
        diagnostic.dispose()
    if remaining() < 2:
        print("  GFP conflict pricing skipped: no time left after diagnosis")
        return None, set()
    priced = price_duties(dual_drivers, dual_coupling, min(3.0, remaining() - 1))
    before = set(rmp.y)
    for driver, columns in priced.items():
        for path, _score in columns:
            if remaining() < 0.5:
                break
            rmp._add_driver_column(driver, path)
    rmp.m.update()
    admitted = set(rmp.y) - before
    print(f"  GFP conflict pricing: admitted {len(admitted)} new duties through master gates")
    if not admitted or remaining() < 1:
        return None, admitted
    repair = rmp.m.copy()
    try:
        repair.Params.OutputFlag = 0
        repair.Params.WorkLimit = GRB.INFINITY
        complete = complete_gfp_crew(rmp, repair, candidate, allowed_z, remaining())
        return complete, admitted
    finally:
        repair.dispose()


def repair_mip_start(rmp, z_lp, y_lp, candidates, time_budget_s, *,
                     improve_neighborhoods=False, complete_gfp_crews=False,
                     price_gfp_duties=None, gfp_prepare_budget_s=12.0,
                     gfp_prepare_fraction=0.35):
    """Solve a restricted copy; transfer a complete feasible start, never bounds."""
    started = monotonic()
    if time_budget_s < 1.0:
        print("  Joint MIP start repair skipped: no time left in the cell budget")
        return None
    timing_started = phase_started = perf_counter()
    phase = "model_update"
    timings = {}

    def next_phase(name):
        nonlocal phase, phase_started
        now = perf_counter()
        timings[phase] = timings.get(phase, 0.0) + now - phase_started
        phase, phase_started = name, now

    model = rmp.m
    model.update()
    next_phase("gfp_crew_preparation")
    completed = None
    generated_y = set()
    if price_gfp_duties is not None and candidates:
        candidate = max(
            candidates,
            key=lambda c: len({
                token for key in c["z"] for token in rmp.loco_col_trips[key]
                if token in rmp.p
            }),
        )
        try:
            _candidate_start(rmp, candidate, set(rmp.z))
        except ValueError:
            completed, generated_y = prepare_gfp_crews(
                rmp, candidate, price_gfp_duties,
                min(
                    gfp_prepare_budget_s,
                    gfp_prepare_fraction
                    * max(0, time_budget_s - (monotonic() - started)),
                ),
            )
    next_phase("column_selection")
    protected_z = set().union(*(candidate["z"] for candidate in candidates))
    protected_y = set().union(*(candidate["y"] for candidate in candidates))
    keep_z = _top_columns(rmp.z, z_lp, protected_z, 4)
    keep_y = _top_columns(rmp.y, y_lp, protected_y, 4)
    next_phase("crew_alternatives")
    keep_y.update(crew_alternatives(rmp, keep_z, y_lp))
    keep_y.update(generated_y)
    if completed is not None:
        keep_z.update(key for key, var in rmp.z.items() if completed[var.index] > 0.5)
        keep_y.update(key for key, var in rmp.y.items() if completed[var.index] > 0.5)
    next_phase("model_copy")
    repair = model.copy()
    try:
        next_phase("bounds_and_hints")
        repair.Params.OutputFlag = 0
        repair.Params.WorkLimit = GRB.INFINITY
        repair.Params.MIPFocus = 1
        repair.Params.Heuristics = 0.5
        repair.Params.MIPGap = 0.02
        repair.Params.StartNodeLimit = 100
        copied_vars = repair.getVars()
        for columns, keep in ((rmp.z, keep_z), (rmp.y, keep_y)):
            for key, var in columns.items():
                copied = copied_vars[var.index]
                if key not in keep:
                    copied.UB = 0.0
                else:
                    value = z_lp.get(key, 0.0) if columns is rmp.z else y_lp.get(key, 0.0)
                    copied.VarHintVal = float(value > 0.5)
                    copied.VarHintPri = 1
        # Model.copy does not copy MIP starts; transfer them by variable position.
        next_phase("existing_start_transfer")
        first_slot = model.NumStart
        repair.NumStart = first_slot + len(candidates)
        for slot in range(first_slot):
            model.Params.StartNumber = slot
            repair.Params.StartNumber = slot
            repair.setAttr("Start", copied_vars, model.getAttr("Start", model.getVars()))
        model.Params.StartNumber = 0
        next_phase("gfp_start_validation_and_transfer")
        incomplete_candidates = []
        for slot, candidate in enumerate(candidates, first_slot):
            repair.Params.StartNumber = slot
            try:
                complete = _candidate_start(rmp, candidate, keep_z)
            except ValueError as error:
                print(f"  GFP pass {slot - first_slot + 1}: needs joint repair ({error})")
                incomplete_candidates.append(candidate)
            else:
                repair.setAttr("Start", copied_vars, complete)
                _install_start(model, complete)
                cancellations = sum(complete[var.index] > 0.5 for var in rmp.p.values())
                print(f"  GFP pass {slot - first_slot + 1}: verified complete start, {cancellations} cancellations")
                continue
            repair.setAttr("Start", copied_vars, [GRB.UNDEFINED] * len(copied_vars))
            for columns, label in ((rmp.z, "z"), (rmp.y, "y")):
                by_resource = defaultdict(list)
                for key in candidate[label]:
                    by_resource[key[0]].append(key)
                for keys in by_resource.values():
                    if len(keys) == 1:
                        var = copied_vars[columns[keys[0]].index]
                        if var.UB > 0.5:
                            var.Start = 1.0
        remaining = time_budget_s - (monotonic() - started)
        if remaining < 1.0:
            print("  Joint MIP start repair skipped: candidate preparation used its budget")
            return None
        next_phase("fixed_crew_completion")
        if complete_gfp_crews and incomplete_candidates and price_gfp_duties is None:
            candidate = max(
                incomplete_candidates,
                key=lambda c: len({
                    str(token) for key in c["z"] for token in rmp.loco_col_trips[key]
                    if not str(token).startswith(("dh_", "start_", "wait_"))
                }),
            )
            completed = complete_gfp_crew(
                rmp, repair, candidate, keep_z, min(5.0, 0.2 * remaining)
            )
            remaining = max(0.0, time_budget_s - (monotonic() - started))
            if remaining < 1:
                print("  Joint route repair skipped: repair budget exhausted")
                return None
        next_phase("joint_solve")
        solve_budget = 0.65 * remaining if improve_neighborhoods else remaining
        repair.Params.TimeLimit = solve_budget
        repair.Params.NoRelHeurTime = min(10.0, 0.25 * solve_budget)
        print(
            f"  Joint MIP start repair: {len(keep_z):,} loco, "
            f"{len(keep_y):,} driver candidates, {solve_budget:.1f}s solve budget"
        )
        repair.optimize()
        next_phase("incumbent_validation")
        values = _validated_values(repair)
        if completed is not None:
            costs = [var.Obj for var in model.getVars()]
            if values is None or sum(c * v for c, v in zip(costs, completed)) < sum(
                c * v for c, v in zip(costs, values)
            ):
                values = completed
        if values is None:
            print(f"  Joint MIP start repair: no incumbent (status {repair.Status}); keeping existing starts")
            return None
        # Only bounds were tightened on the copy, so its feasible solution also
        # satisfies the unrestricted model with identical variable ordering.
        next_phase("start_installation")
        _install_start(model, values)
        next_phase("neighborhood_improvement")
        if improve_neighborhoods:
            improved = improve_joint_neighborhoods(
                rmp, repair, values, z_lp, y_lp,
                max(0.0, time_budget_s - (monotonic() - started)),
            )
            if improved != values:
                _install_start(model, improved)
                values = improved
        next_phase("result_summary")
        cancellations = sum(values[var.index] > 0.5 for var in rmp.p.values())
        objective = sum(var.Obj * value for var, value in zip(model.getVars(), values))
        print(
            f"  Verified joint MIP start: {cancellations} cancellations, "
            f"objective {objective:,.1f}, {monotonic() - started:.1f}s"
        )
        return {"cancellations": cancellations, "objective": objective}
    finally:
        next_phase("dispose")
        try:
            repair.dispose()
        finally:
            next_phase("finished")
            print("  Joint MIP start repair timings: " + json.dumps({
                "budget_s": time_budget_s,
                "total_s": perf_counter() - timing_started,
                "phases_s": timings,
            }, sort_keys=True))
