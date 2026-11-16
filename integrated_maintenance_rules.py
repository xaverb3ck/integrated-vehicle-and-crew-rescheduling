"""Integrated_Loco_Maintenance locomotive maintenance rules for the sequential pipeline.

Nothing is copied: the maintenance functions and the cells that configure the
maintenance parameters and index the per-locomotive state are extracted from
Integrated_Loco_Maintenance.ipynb at load time and executed in a namespace
reconstructed from the sequential pipeline's locomotive pickle (the notebook's
cells "Load matching input data", "Materialize deadheads" and "Prepare resource
metadata" provide the inputs rebuilt here). A locomotive column is admissible
iff the integrated notebook's ``_loco_maint_feasible`` accepts it; infeasible
pool columns are repaired to ``_loco_maint_feasible_prefix`` as the integrated
master does, and infeasible priced columns are skipped as its pricer does.
"""
from __future__ import annotations

import ast
import contextlib
import json
import math
import os
from pathlib import Path

from integrated_driver_rules import load_full_shortest_paths

ROOT = Path(__file__).resolve().parent
MAINTENANCE_NOTEBOOK = ROOT / "Integrated_Loco_Maintenance.ipynb"
RULE_FUNCTIONS = (
    "_loco_id_candidates", "_maint_station_ok", "_loco_maint_init_state", "_loco_maint_step",
    "_loco_maint_feasible", "_loco_maint_feasible_prefix", "_loco_maint_binds",
    "_stn_sp_km", "_loco_home_station",
)
TRIP_INDEX_CELL = "# Set distance costs and index locomotive trip distances."
MAINT_CONFIG_CELL = "# Configure maintenance and index initial locomotive state and reset stations."
_NON_PRODUCTIVE = ("dh_", "start_", "wait_")


def _code_cells(notebook: Path):
    data = json.loads(Path(notebook).read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in data["cells"] if cell["cell_type"] == "code"]


def maintenance_rule_sources(notebook: Path = MAINTENANCE_NOTEBOOK) -> dict:
    """Return the notebook's source for each maintenance rule function."""
    found = {}
    for source in _code_cells(notebook):
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in RULE_FUNCTIONS:
                found.setdefault(node.name, ast.get_source_segment(source, node))
    missing = sorted(set(RULE_FUNCTIONS) - set(found))
    if missing:
        raise ValueError(f"{notebook} lacks maintenance rule functions: {missing}")
    return found


def maintenance_cell_source(marker: str, notebook: Path = MAINTENANCE_NOTEBOOK) -> str:
    """Return the code cell that starts with ``marker``."""
    for source in _code_cells(notebook):
        if source.lstrip().startswith(marker):
            return source
    raise ValueError(f"{notebook} lacks the cell {marker!r}")


def maintenance_parameters(notebook: Path = MAINTENANCE_NOTEBOOK) -> dict:
    """The notebook's top-level ``MAINT_* = <constant expression>`` settings."""
    params = {}
    for node in ast.parse(maintenance_cell_source(MAINT_CONFIG_CELL, notebook)).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id.startswith("MAINT_")):
            expr = ast.Expression(node.value)
            params[node.targets[0].id] = eval(compile(expr, "<maint param>", "eval"), {"__builtins__": {}})
    return params


def build_maintenance_rules(data_locomotive: dict, full_sp_data: dict, trip_lookup: dict | None = None,
                            notebook: Path = MAINTENANCE_NOTEBOOK, verbose: bool = True) -> dict:
    """Namespace with the maintenance notebook's rules bound to this instance's data.

    ``trip_lookup`` defaults to the locomotive pickle's retained trips keyed by
    trip id, the same records the integrated notebook reads from the drivers pickle.
    """
    if trip_lookup is None:
        trip_lookup = {t["id"]: t for t in data_locomotive.get("trips_after", [])}
    loco_graph = data_locomotive["duty_graph"]
    loco_paths = data_locomotive["paths"]
    loco_origins = data_locomotive.get("valid_origins", [])
    origin_lookup = {origin[0]: origin[1] for origin in loco_origins}

    curr_station = {}
    for key, info in trip_lookup.items():
        curr_station[key] = info["origin"]
        curr_station[key if isinstance(key, str) else str(key)] = info["origin"]

    L = set(loco_paths.keys())
    loco_adj = loco_graph["adjacency_list"]
    loco_nodes_all = {str(n) for n in loco_graph["nodes"]}
    loco_trip_nodes = {n for n in loco_nodes_all if not n.startswith("start_")}
    origin_ids = {str(entry[0]) for entry in loco_origins}
    loco_start_for_L = {}
    for l in L:
        l_s = str(l)
        if l_s in origin_ids:
            loco_start_for_L[l] = l_s
        elif f"start_{l_s}" in origin_ids:
            loco_start_for_L[l] = f"start_{l_s}"
        elif l_s.startswith("start_") and l_s[6:] in origin_ids:
            loco_start_for_L[l] = l_s
        else:
            candidate = f"start_{l_s}"
            if candidate in loco_adj or any(str(k) == candidate for k in loco_adj):
                loco_start_for_L[l] = candidate
            else:
                loco_start_for_L[l] = l_s

    node_dep, node_arr = {}, {}
    for n in loco_trip_nodes:
        try:
            info = trip_lookup.get(n) or trip_lookup.get(int(n))
        except (TypeError, ValueError):
            info = None
        if info:
            dep, arr = info.get("departure_time"), info.get("arrival_time")
            if dep is not None and math.isfinite(dep):
                node_dep[n] = dep
            if arr is not None and math.isfinite(arr):
                node_arr[n] = arr

    # Trip-only adjacency, as the integrated notebook builds it for _loco_maint_binds.
    loco_adj_trip = {}
    for k, neighbors in loco_adj.items():
        kept = [str(n) for n in neighbors if str(n) in loco_trip_nodes]
        if kept:
            loco_adj_trip[str(k)] = kept

    namespace = {
        "math": math, "json": json, "L": L, "valid_locos": data_locomotive.get("valid_locos", {}),
        "loco_graph": loco_graph, "loco_trip_nodes": loco_trip_nodes, "trip_lookup": trip_lookup,
        "origin_lookup": origin_lookup, "loco_start_for_L": loco_start_for_L, "loco_adj_trip": loco_adj_trip,
        "curr_station": curr_station, "node_dep": node_dep, "node_arr": node_arr,
        "_dh_sp_data": data_locomotive.get("optimized_disrupted_shortest_path_data", {}),
        "_full_sp_data": full_sp_data, "_LOCO_SPEED_KMH": 57.0,
    }
    sources = maintenance_rule_sources(notebook)
    name = Path(notebook).name
    for fn in RULE_FUNCTIONS:
        exec(compile(sources[fn], f"<{name}:{fn}>", "exec"), namespace)
    cwd = os.getcwd()
    with contextlib.ExitStack() as stack:
        if not verbose:
            stack.enter_context(contextlib.redirect_stdout(stack.enter_context(open(os.devnull, "w"))))
        exec(compile(maintenance_cell_source(TRIP_INDEX_CELL, notebook), f"<{name}:trip index>", "exec"), namespace)
        # The configuration cell resolves MAINT_NETWORK_JSON relative to the notebook's directory.
        os.chdir(Path(notebook).resolve().parent)
        try:
            exec(compile(maintenance_cell_source(MAINT_CONFIG_CELL, notebook), f"<{name}:maintenance>", "exec"),
                 namespace)
        finally:
            os.chdir(cwd)
    # The sequential toggle decides whether maintenance applies; the limits stay the notebook's.
    namespace["MAINT_ENABLED"] = True
    return namespace


def _is_productive(rules: dict, node) -> bool:
    return rules["curr_station"].get(node) is not None and not str(node).startswith(_NON_PRODUCTIVE)


def path_cost(path, edge_costs: dict, trip_lookup: dict) -> float:
    """Kilometer cost of a pool path, summed edge by edge as LResP's pricer does."""
    total = 0.0
    for u, v in zip(path, path[1:]):
        t = trip_lookup.get(v)
        total += edge_costs.get((u, v), t["distance"] if t else 0)
    return total


def filter_path_pool(rules: dict, all_paths: dict, path_costs: dict, edge_costs: dict,
                     trip_lookup: dict):
    """Keep maintenance-feasible pool columns, repair the others to their longest
    feasible prefix and return ``(paths, costs, stats)``.

    Equivalent to calling ``_loco_maint_feasible``/``_loco_maint_feasible_prefix``
    on every column, but faster: locomotives for which the notebook's
    ``_loco_maint_binds`` proves that no duty-graph route can reach the limit
    keep their pool unchecked, and consecutive columns sharing a prefix reuse
    the maintenance states of that prefix (the stepper is pure).
    Feasible columns keep their original order and cost; distinct repaired
    prefixes are appended. A locomotive left without columns gets its empty
    route (start node only), like the integrated seed's empty column.
    """
    step = rules["_loco_maint_step"]
    init = rules["_loco_maint_init_state"]
    binds = rules["_loco_maint_binds"]
    stats = {"initial_kept": 0, "initial_repaired": 0, "initial_skipped": 0,
             "repaired_added": 0, "empty_added": 0, "priced_skipped": 0}
    new_paths, new_costs = {}, {}
    for lid, loco_paths in all_paths.items():
        if loco_paths and not binds(lid):
            new_paths[lid], new_costs[lid] = loco_paths, path_costs[lid]
            stats["initial_kept"] += len(loco_paths)
            continue
        kept_paths, kept_costs, repaired = [], [], []
        seen = set()
        prev, states, prev_fail = (), [init(lid)], None
        for i, path in enumerate(loco_paths):
            path = tuple(path)
            k = 0
            limit = min(len(prev), len(path))
            while k < limit and prev[k] == path[k]:
                k += 1
            if prev_fail is not None and prev_fail < k:
                fail = prev_fail
            else:
                del states[k + 1:]
                fail = None
                state = states[k]
                for j in range(k, len(path)):
                    ok, state = step(lid, state, path[j])
                    if not ok:
                        fail = j
                        break
                    states.append(state)
            prev, prev_fail = path, fail
            if fail is None:
                kept_paths.append(loco_paths[i])
                kept_costs.append(path_costs[lid][i])
                seen.add(path)
                stats["initial_kept"] += 1
                continue
            prefix = path[:fail]
            if not any(_is_productive(rules, n) for n in prefix):
                stats["initial_skipped"] += 1
                continue
            stats["initial_repaired"] += 1
            repaired.append(prefix)
        for prefix in repaired:
            if prefix not in seen:
                seen.add(prefix)
                kept_paths.append(prefix)
                kept_costs.append(path_cost(prefix, edge_costs, trip_lookup))
                stats["repaired_added"] += 1
        if not kept_paths:
            start = rules["loco_start_for_L"].get(lid, f"start_{lid}")
            kept_paths.append((start,))
            kept_costs.append(0.0)
            stats["empty_added"] += 1
        new_paths[lid], new_costs[lid] = kept_paths, kept_costs
    return new_paths, new_costs, stats


__all__ = [
    "build_maintenance_rules", "filter_path_pool", "load_full_shortest_paths", "maintenance_cell_source",
    "maintenance_parameters", "maintenance_rule_sources", "path_cost",
]
