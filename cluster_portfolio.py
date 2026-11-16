"""Isolated SLURM portfolio; run --help for preparation, workers, and aggregation.

By default each instance runs the best five-minute search "duty-start-reuse-fast"
(duty-start copy, compact crew-aware MIP, exact greedy start, greedy driver reuse,
300 s pipeline budget). Use --searches standard for the original standard search.

The "standard" search (seed 0) runs on 64 CPUs: the
six greedy full-plan passes run in parallel forked workers and Gurobi uses all
threads, so wall time stays that of a single run. The opt-in "cancel-focused"
search multiplies the cancellation penalty by 10 while retaining the same time
budgets; its higher operating cost and MIP gap are not directly comparable to
standard. The "concurrent" search
(final MIP with Gurobi ConcurrentMIP=4) and the older serial portfolio
(standard seed 0, diverse seed 1, diverse-retained seed 2 with larger
column-retention targets) are still available via --searches. The opt-in
"standard-seed-2" search repeats standard with only its random seed changed,
for direct comparison with standard and diverse (seed 1). These searches run
serially and use additional CPU-hours. All keep the original notebook time
budgets and objective. Aggregation ranks successful exports by cancellations,
then objective; this is a selection policy, not a new solver objective.
The opt-in "compact" search bounds cancellation-related column alternatives
and uses a cancellation-first repair copy with a validation time reserve.
Its final master keeps the standard weighted objective and time budgets.
When repair produces a validated start, the final solve cannot increase its
cancellation count to save operating cost. The standard search stays unchanged.
The "compact-crew" variant uses the same compact pool and time budget, first
solving compatible duties and activation prefixes for the best GFP route plan,
then releasing those routes for joint repair. Only a fully validated start is
transferred; the crew phase does not fix any bounds on the final master.
The "compact-crew-polish" variant reserves up to 60 seconds (30% of remaining
final-stage time) for cancellation-first neighborhoods after the main solve.
Only a better, validated solution is published, using unrestricted master
bounds and the original weighted objective. No improvement is guaranteed.
Unused polish time is returned to an incumbent-preserving full-bound solve.
The "compact-crew-recovery" variant additionally diagnoses retained-pool gaps,
restores focused discarded routes/duties and generates reachable single-trip
routes with conflict-priced driver alternatives on an isolated master. It
expands neighborhoods after stalls. All work shares the existing final-stage
cap; baselines without polish are unchanged. Regeneration is a heuristic, not
proof that a target trip can be jointly operated.
The paired "compact-crew-fast" and "global-recovery-fast" searches each have a
300-second worker budget including preparation, pipeline execution and validation.
Fast searches keep the 30s/pass GFP allowance, allow two constructive rounds
within 18s, skip bootstrap/rescue rounds, and allow up to 40s of actual pricing.
Pricing starts a fresh clock after construction, reserves 80s for the final
stage/export, and reports started/completed iteration counts. Fast global
recovery reserves at most 20s / 25% of remaining solve time for polishing.
Global recovery optimizes cancellations on the expanded pool without fixing
resources, then minimizes cost with a cancellation cap. Timeout is a failed
experiment, never a partial success. Existing search budgets are unchanged.
The opt-in "focused-cancel-fast" uses smaller pricing/admission batches, protects
GFP/LP-supported and bounded canceled-trip alternatives plus actual crew-row
support during pruning/filtering, and puts cancellation-first optimization in
the main solve. Its 300-second deadline is unchanged. Individual crew-row support
does not prove a joint feasible assignment; only validated incumbents are exported.
The opt-in "baseline-cancel-fast" changes only the final solve strategy relative
to "compact-crew-fast": baseline pricing, pruning, filtering, and repair are
unchanged. It minimizes cancellations before capped weighted-cost refinement.
Global solves reserve candidate-validation time; refinement validation timeouts
retain the last validated improvement for publication, never an unchecked candidate.
The paired "pool-audit-fast" and "coupled-pool-fast" searches audit cancellation-only
LP bounds before and after final filtering (up to six seconds each, inside 300s).
The latter keeps 16 rather than eight alternatives per resource, all positive-LP
columns, and actual crew-row support from up to four distinct drivers per token.
This support is not proof of joint feasibility. Both use baseline pricing and
weighted final solving; incomplete audits explicitly report unavailable bounds.
The diagnostic "lp-convergence" search (45-minute worker budget, one-hour SLURM
limit) prices until 300s remain, without cancellation-plateau early stops, and
audits the cancellation-only LP bound of the restricted pool every round, before
and after pricing-stage pruning. Temporary shake bans are lifted in the audit copy.
These bounds describe only generated columns: a falling trace means pricing is the
bottleneck; a flat trace well above a known result indicates a model difference.
It is not a five-minute candidate and is excluded from the fast SLURM limit.
The five-minute "relax-labels-fast", "relax-deadhead-fast", and "relax-both-fast"
searches compare against "pool-audit-fast". They loosen only driver-pricing search
limits (4x labels per node and driver nodes; 2x pricer deadhead radius/travel time);
column admission and every operating rule are unchanged, so solutions stay valid.
Pricing time allowances are unchanged, so a wider search may finish fewer rounds.
The five-minute "pricer-diag-fast" control logs, per round, where the driver pricer
drops drivers (time allowance, zero dual, upper bound) and improving duties (the
filter requiring coverage of a blocked/canceled trip). "pricer-open-fast" is
identical but keeps improving duties that cover no such trip; those covering one
still rank first. Admission and operating rules are unchanged in both.
"pricer-fix-fast" fixes driver-pricer path reconstruction: outside crew-conflict
mode, each duty's first label had no parent, so its first trip was dropped from
the returned duty (one-trip duties vanished entirely). The fix uses the existing
crew-mode start sentinel. "pricer-fix-open-fast" combines the fix and open filter.
"parallel-fix-fast" and "parallel-fix-open-fast" add forked driver pricing with 32
workers (capped at ~2 GiB available RAM each; serial fallback without fork). Each
round prices up to 6 drivers per worker with an 8s allowance per worker instead of
one serial 5s allowance. Workers return duties, new deadhead edges, skip flags, and
counters; the parent merges them and still admits every duty through the usual checks.
"duty-start-fast" is "compact-crew-fast" running the generated copy
Integrated_Open_Duty_Start.ipynb instead of Integrated_Open_Duty.ipynb
(see make_duty_start_notebook.py): availability converted to epoch seconds, and
drivers on duty at the disruption count 12 h from availability while all others
count from their first task. Integrated_all reads CLUSTER_INTEGRATED_NOTEBOOK.
"duty-start-exact-fast" adds CLUSTER_EXACT_GFP_START: the best greedy-plan pass is
evaluated exactly in the master (each route active up to its first uncrewed
token), validated, kept as a fallback start, and used as the crew repair's start.
"duty-start-repo-crew-fast" also sets CLUSTER_GFP_REPO_CREW: the greedy plan only
commits a locomotive deadhead into a same-station (driverless) trip when a driver
can crew that deadhead; in the master such an uncrewed deadhead stops the route.
"duty-start-reuse-fast" and "duty-start-reuse-crew-fast" set CLUSTER_GFP_DRIVER_REUSE
(on top of the exact start, the second also with the deadhead crews): a driver who
hands over a locomotive keeps the duty and may crew another locomotive, instead of
being retired for the rest of the greedy plan.
"integrated-baseline-fast", "integrated-buy-time-fast", and "integrated-maintenance-fast"
run the root Integrated_Baseline_Clean, Integrated_Buy_Time _Clean, and
Integrated_Loco_Maintenance notebooks with the same five-minute settings (compact
crew-aware MIP start, exact greedy start, driver reuse). Their drivers' initial
repositioning deadhead still counts toward the 12-hour shift, and their driver paths
come from drivers_return_required.ipynb (duties return to the end station); all other searches
use drivers_open_duty.ipynb (open-ended duties).
"sequential-fast" runs the sequential pipeline (sequential_ColCost_LPcontig.ipynb with
LResP_optimized.ipynb) through Integrated_all under the same five-minute deadline; its
driver paths come from drivers_return_required.ipynb and its duties follow
Integrated_Baseline_Clean's rules (integrated_driver_rules.py).

Run on the cluster:
    bash submit_cluster_portfolio.sh
    bash submit_cluster_portfolio.sh --instances all

All available instances run by default; use --instances S10,S12,S15,S18 for a pilot.
Submissions use one search at a time and queue behind existing LResP jobs to
respect license concurrency. Every worker checks license access on its node.
Each search uses a clean snapshot without
old results, caches, or license files. Logs and all candidates remain under
cluster_runs/<run-id>; combined results go to results/cluster_portfolio/<run-id>.
Aggregation includes explicit pipeline, solver, and executed-notebook log files
from every search (not just the winner) under logs/<task-index>/.
This uses more CPU-hours, and queued searches can extend total batch duration.
No old solution is treated as feasible without rerunning the existing pipeline.
Productive assignments are set covering: repeated trip rows are allowed and
reported. Validation checks the original prepared trip universe, cancellation
IDs, coverage of every noncanceled trip, and export/solver consistency.
Single-search pilot: bash submit_cluster_portfolio.sh --instances S01 --searches standard
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VARIANTS = (
    {"name": "standard", "seed": 0, "retain_columns": False, "concurrent_mip": 1},
    {"name": "diverse", "seed": 1, "retain_columns": False, "concurrent_mip": 1},
    {"name": "diverse-retained", "seed": 2, "retain_columns": True, "concurrent_mip": 1},
    {"name": "concurrent", "seed": 0, "retain_columns": False, "concurrent_mip": 4},
    {"name": "cancel-focused", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "cancel_penalty_multiplier": 10},
    {"name": "standard-seed-2", "seed": 2, "retain_columns": False, "concurrent_mip": 1},
    {"name": "compact", "seed": 0, "retain_columns": False, "concurrent_mip": 1,
     "compact_mip": True},
    {"name": "compact-crew", "seed": 0, "retain_columns": False, "concurrent_mip": 1,
     "compact_mip": True, "crew_aware_start": True},
    {"name": "compact-crew-polish", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "polish_incumbent": True},
    {"name": "compact-crew-recovery", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "polish_incumbent": True, "targeted_recovery": True},
    {"name": "compact-crew-fast", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "pipeline_budget_s": 300},
    {"name": "global-recovery-fast", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "polish_incumbent": True, "targeted_recovery": True,
     "global_recovery": True, "pipeline_budget_s": 300},
    {"name": "focused-cancel-fast", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "focused_cancellation": True, "pipeline_budget_s": 300},
    {"name": "baseline-cancel-fast", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "cancellation_first_main": True, "pipeline_budget_s": 300},
    {"name": "pool-audit-fast", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "pool_audit": True, "pipeline_budget_s": 300},
    {"name": "coupled-pool-fast", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "pool_audit": True, "coupled_pool": True, "pipeline_budget_s": 300},
    {"name": "lp-convergence", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "pool_audit": True, "lp_convergence": True, "pipeline_budget_s": 2700},
    *({"name": f"relax-{relax}-fast", "seed": 0, "retain_columns": False,
       "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
       "pool_audit": True, "pricing_relax": relax, "pipeline_budget_s": 300}
      for relax in ("labels", "deadhead", "both")),
    {"name": "pricer-diag-fast", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "pool_audit": True, "pricer_diag": True, "pipeline_budget_s": 300},
    {"name": "pricer-open-fast", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "pool_audit": True, "pricer_diag": True, "driver_pricer_open": True,
     "pipeline_budget_s": 300},
    {"name": "pricer-fix-fast", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "pool_audit": True, "pricer_diag": True, "driver_path_fix": True,
     "pipeline_budget_s": 300},
    {"name": "pricer-fix-open-fast", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "pool_audit": True, "pricer_diag": True, "driver_pricer_open": True,
     "driver_path_fix": True, "pipeline_budget_s": 300},
    *({"name": name, "seed": 0, "retain_columns": False,
       "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
       "pool_audit": True, "pricer_diag": True, "driver_path_fix": True,
       **({"driver_pricer_open": True} if opened else {}),
       "pricer_workers": 32, "pipeline_budget_s": 300}
      for name, opened in (("parallel-fix-fast", False), ("parallel-fix-open-fast", True))),
    {"name": "duty-start-fast", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "integrated_notebook": "Integrated_Open_Duty_Start.ipynb", "pipeline_budget_s": 300},
    {"name": "duty-start-exact-fast", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "exact_gfp_start": True,
     "integrated_notebook": "Integrated_Open_Duty_Start.ipynb", "pipeline_budget_s": 300},
    {"name": "duty-start-repo-crew-fast", "seed": 0, "retain_columns": False,
     "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
     "exact_gfp_start": True, "gfp_repo_crew": True,
     "integrated_notebook": "Integrated_Open_Duty_Start.ipynb", "pipeline_budget_s": 300},
    *({"name": name, "seed": 0, "retain_columns": False,
       "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
       "exact_gfp_start": True, "gfp_driver_reuse": True,
       **({"gfp_repo_crew": True} if crew else {}),
       "integrated_notebook": "Integrated_Open_Duty_Start.ipynb", "pipeline_budget_s": 300}
      for name, crew in (("duty-start-reuse-fast", False), ("duty-start-reuse-crew-fast", True))),
    # Root Integrated_* notebooks with the same winning settings (initial driver
    # deadheads still count toward the shift).
    *({"name": name, "seed": 0, "retain_columns": False,
       "concurrent_mip": 1, "compact_mip": True, "crew_aware_start": True,
       "exact_gfp_start": True, "gfp_driver_reuse": True,
       "integrated_notebook": notebook, "drivers_notebook": "drivers_return_required.ipynb",
       "pipeline_budget_s": 300}
      for name, notebook in (
          ("integrated-baseline-fast", "Integrated_Baseline_Clean.ipynb"),
          ("integrated-buy-time-fast", "Integrated_Buy_Time _Clean.ipynb"),
          ("integrated-maintenance-fast", "Integrated_Loco_Maintenance.ipynb"),
      )),
    # Sequential pipeline (LResP locomotive stage, then driver CG) through the same
    # runner and five-minute deadline, with Integrated_Baseline_Clean's driver rules.
    {"name": "sequential-fast", "seed": 0, "retain_columns": False, "concurrent_mip": 1,
     "integrated_notebook": "sequential_ColCost_LPcontig.ipynb",
     "drivers_notebook": "drivers_return_required.ipynb", "pipeline_budget_s": 300},
)
BASELINE_NOTEBOOK = "Integrated_Open_Duty.ipynb"
SEQUENTIAL_NOTEBOOK = "sequential_ColCost_LPcontig.ipynb"
# Open-ended driver paths (open-duty versions) vs. paths that return to the end station.
OPEN_DRIVERS_NOTEBOOK = "drivers_open_duty.ipynb"
RETURNING_DRIVERS_NOTEBOOK = "drivers_return_required.ipynb"
INTEGRATED_NOTEBOOKS = (
    "Integrated_Baseline_Clean.ipynb", "Integrated_Buy_Time _Clean.ipynb",
    "Integrated_Loco_Maintenance.ipynb",
)
DEFAULT_SEARCHES = "duty-start-reuse-fast"
SERIAL_PORTFOLIO = "standard,diverse,diverse-retained"


def require_cluster() -> None:
    if sys.platform != "linux" or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Workers require a Linux SLURM allocation; do not run on a login node.")


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_files(root: Path) -> list[Path]:
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
    paths = {Path(p) for p in tracked.decode("utf-8").split("\0") if p}
    paths.update(Path(p) for p in (
        "cluster_portfolio.py", "submit_cluster_portfolio.sh", "run_cluster_portfolio.slurm",
        "cluster_experiments.py", "submit_cluster_experiments.sh",
    ))
    excluded = {
        ".git", ".venv", ".vscode", "results", "graphs_and_paths", "grb_nodes",
        "cluster_runs", "old", "tests", "Papers for CG", "__pycache__",
    }
    return sorted(
        p for p in paths
        if (root / p).is_file()
        and not any(part in excluded or part.startswith("batch_runs") for part in p.parts)
        and p.suffix.lower() not in {".lic", ".pkl", ".pickle", ".out", ".err", ".log", ".pyc"}
        and (
            p.suffix.lower() != ".ipynb"
            or p.name in {
                "Integrated_all.ipynb", "locomotive_rescheduling.ipynb",
                OPEN_DRIVERS_NOTEBOOK, RETURNING_DRIVERS_NOTEBOOK, "Integrated_Open_Duty.ipynb",
                "Integrated_Open_Duty_Start.ipynb", *INTEGRATED_NOTEBOOKS,
                SEQUENTIAL_NOTEBOOK, "LResP_optimized.ipynb",
            }
        )
    )


def prepare(root: Path, instances: str, searches: str = DEFAULT_SEARCHES) -> Path:
    if os.environ.get("CLUSTER_GFP_STATIONARY_CREW", "0") != "0":
        raise ValueError(
            "CLUSTER_GFP_STATIONARY_CREW was withdrawn after a quality regression. "
            "Unset it: baseline GFP columns are retained and MIP starts use separate joint repair."
        )
    selected = select_instances(root, instances)
    variants = list(VARIANTS) if searches == "all" else [
        variant for variant in VARIANTS if variant["name"] in searches.split(",")
    ]
    if searches != "all" and (
        not variants or len(variants) != len(searches.split(","))
    ):
        raise ValueError(
            "Select unique search names: standard, diverse, diverse-retained, concurrent, "
            "cancel-focused, standard-seed-2, compact, compact-crew, "
            "compact-crew-polish, compact-crew-recovery, compact-crew-fast, "
            "global-recovery-fast, focused-cancel-fast, baseline-cancel-fast, "
            "pool-audit-fast, coupled-pool-fast, lp-convergence, relax-labels-fast, "
            "relax-deadhead-fast, relax-both-fast, pricer-diag-fast, pricer-open-fast, "
            "pricer-fix-fast, pricer-fix-open-fast, parallel-fix-fast, parallel-fix-open-fast, "
            "duty-start-fast, duty-start-exact-fast, duty-start-repo-crew-fast, "
            "duty-start-reuse-fast, duty-start-reuse-crew-fast, integrated-baseline-fast, "
            "integrated-buy-time-fast, integrated-maintenance-fast, sequential-fast, or all."
        )
    tasks = [
        {"instance": instance, **variant}
        for instance in selected
        for variant in variants
    ]
    return write_run(root, tasks, {"selection_policy": "fewest cancellations, then lowest objective"})


def select_instances(root: Path, instances: str) -> list[str]:
    available = sorted(p.stem for p in (root / "validation" / "single_type").glob("S*.json"))
    selected = available if instances == "all" else instances.upper().split(",")
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select a nonempty, nonduplicated instance list.")
    missing = set(selected) - set(available)
    if missing:
        raise ValueError(f"Missing instances: {sorted(missing)}")
    return selected


def write_run(root: Path, tasks: list[dict], extra: dict) -> Path:
    """Snapshot the source and write a manifest for the given worker tasks."""
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = root / "cluster_runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    archive = run_dir / "source.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in snapshot_files(root):
            if p.suffix.lower() == ".ipynb":
                notebook = json.loads((root / p).read_text(encoding="utf-8"))
                for cell in notebook.get("cells", []):
                    if cell.get("cell_type") == "code":
                        cell["outputs"] = []
                        cell["execution_count"] = None
                z.writestr(p.as_posix(), json.dumps(notebook))
            else:
                z.write(root / p, p.as_posix())
    manifest = {
        "run_id": run_id,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode().strip(),
        "source_sha256": file_checksum(archive),
        **extra,
        "tasks": tasks,
    }
    write_json(run_dir / "manifest.json", manifest)
    return run_dir / "manifest.json"


def load_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    digest = file_checksum(path.parent / "source.zip")
    if digest != manifest["source_sha256"]:
        raise ValueError("Source snapshot checksum mismatch.")
    return manifest


def graph_suffix(graph_size: int = 100) -> str:
    """Integrated_all's output-folder suffix for a graph-size percentage."""
    return "" if int(graph_size) == 100 else f"_G{int(graph_size)}"


def hard_limit_s(task: dict) -> float | None:
    """Wall time after which a worker's pipeline is killed.

    Fast searches are killed at their budget. Experiments with "soft_budget" keep
    a result that finishes slightly late; they are only killed after a grace period
    of half the budget (at least 120 s) and report the overrun instead.
    """
    budget = task.get("pipeline_budget_s")
    if not budget:
        return None
    return budget + (max(120.0, 0.5 * budget) if task.get("soft_budget") else 0.0)


def candidate_metrics(workspace: Path, instance: str, notebook: str = BASELINE_NOTEBOOK,
                      graph_size: int = 100) -> dict:
    partial = json.loads(
        (workspace / "results" / f"partial_results{graph_suffix(graph_size)}" / f"{instance}.json")
        .read_text(encoding="utf-8")
    )
    if partial["instance"] != instance or len(partial["steps"]) != 3:
        raise ValueError("Unexpected instance or incomplete pipeline.")
    if not all(step["ok"] for step in partial["steps"]):
        raise ValueError(f"Pipeline failed: {partial['steps']}")
    step = next(s for s in partial["steps"] if s["step_name"] == notebook)
    metrics = step["metrics"]
    objective = metrics["objective_value"]
    canceled = metrics["n_canceled"]
    if (
        metrics["sol_count"] < 1
        or not isinstance(objective, (int, float)) or not math.isfinite(objective)
        or not isinstance(canceled, int) or canceled < 0
    ):
        raise ValueError("Missing feasible solution or invalid objective/cancellation metrics.")
    for name in ("constraint_violation", "bound_violation", "integer_violation"):
        value = metrics.get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value > 1e-5 or value < 0:
            raise ValueError(f"Missing or excessive solver feasibility violation: {name}={value}")
    # Read only the private export produced by this worker's trusted source snapshot.
    with (workspace / "graphs_and_paths" / f"solution_export_{instance}.pkl").open("rb") as f:
        export = pickle.load(f)
    summary = export["summary"]
    driver_data = workspace / "graphs_and_paths" / "drivers_integrated.pkl"
    if not driver_data.is_file():
        driver_data = workspace / "graphs_and_paths" / "drivers.pkl"
    with driver_data.open("rb") as f:
        data = pickle.load(f)
    productive_ids = {
        str(trip) for trip in data["all_trips_including_deadheads"]
        if not str(trip).startswith(("dh_", "wait_"))
    }
    del data
    productive_rows = [row for row in export["rows"] if row["trip_type"] == "productive"]
    coverage = Counter(str(row["trip_id"]) for row in productive_rows)
    canceled_ids = {str(trip) for trip in export["canceled_trips"]}
    unknown_ids = (set(coverage) | canceled_ids) - productive_ids
    uncovered_ids = productive_ids - canceled_ids - set(coverage)
    checks = {
        "source": (export["source"], "sequential_colcost" if notebook == SEQUENTIAL_NOTEBOOK else "integrated"),
        "n_canceled": (summary["n_canceled"], canceled),
        "canceled_list_length": (len(export["canceled_trips"]), canceled),
        "canceled_unique_count": (len(canceled_ids), canceled),
        "productive_row_count": (summary["n_productive"], len(productive_rows)),
        "productive_total": (summary["n_productive_total"], len(productive_ids)),
    }
    mismatches = {
        name: {"actual": actual, "expected": expected}
        for name, (actual, expected) in checks.items() if actual != expected
    }
    if not math.isclose(summary["objective"], objective, rel_tol=1e-8, abs_tol=1e-5):
        mismatches["objective"] = {"actual": summary["objective"], "expected": objective}
    if unknown_ids:
        mismatches["unknown_trip_ids"] = sorted(unknown_ids)
    if uncovered_ids:
        mismatches["uncovered_noncanceled_trip_ids"] = sorted(uncovered_ids)
    if mismatches:
        raise ValueError("Export and solver metrics disagree: " + json.dumps(mismatches))
    workbook = workspace / "results" / "solutions" / f"Solution_Integrated_Joint_Fast_{instance}.xlsx"
    if not workbook.is_file():
        raise ValueError("Detailed solution workbook was not exported.")
    return {
        **metrics,
        "n_productive_total": len(productive_ids),
        "productive_unique_covered": len(coverage),
        "productive_overcovered_trips": sum(count > 1 for count in coverage.values()),
        "productive_extra_assignments": sum(count - 1 for count in coverage.values()),
        "canceled_but_covered_trips": len(canceled_ids & set(coverage)),
        "pipeline_duration_s": sum(s["duration_s"] for s in partial["steps"]),
    }


def check_license() -> dict:
    """Test the actual compute node without printing license parameters."""
    import gurobipy as gp

    license_path = Path(os.environ["GRB_LICENSE_FILE"])
    if not license_path.is_absolute() or not license_path.is_file() or license_path.stat().st_size == 0:
        raise ValueError("GRB_LICENSE_FILE must reference a readable, nonempty absolute file.")
    with license_path.open("rb") as f:
        f.read(1)
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model(env=env) as model:
            model.Params.Threads = 1
            x = model.addVar(lb=0, ub=1)
            model.setObjective(x, gp.GRB.MAXIMIZE)
            model.optimize()
            if model.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f"Gurobi license preflight solve failed: status {model.Status}")
    return {"ok": True, "node": os.environ.get("SLURMD_NODENAME", ""), "version": list(gp.gurobi.version())}


def run_worker(manifest_path: Path, index: int) -> None:
    require_cluster()
    manifest = load_manifest(manifest_path)
    if not 0 <= index < len(manifest["tasks"]):
        raise ValueError(f"Invalid task index: {index}")
    task = manifest["tasks"][index]
    workspace = manifest_path.parent / "workers" / f"{index:04d}"
    workspace.mkdir(parents=True, exist_ok=False)
    status = {**task, "task_index": index, "ok": False}
    started = time.perf_counter()
    try:
        status["license_preflight"] = check_license()
        with zipfile.ZipFile(manifest_path.parent / "source.zip") as z:
            for name in z.namelist():
                if Path(name).is_absolute() or ".." in Path(name).parts:
                    raise ValueError(f"Unsafe snapshot member: {name}")
            z.extractall(workspace)
        (workspace / "results").mkdir(exist_ok=True)
        updates = {
            "INSTANCES_TO_RUN": [task["instance"]],
            "PURGE_ALL_BEFORE_RUN": False,
            "STOP_ON_ERROR": True,
            "SKIP_EXISTING": False,
            "GRAPH_SIZE_PERCENTAGE": int(task.get("graph_size", 100)),
            "INTER_INSTANCE_SETTLE_S": 0,
        }
        updates_path = workspace / "updates.json"
        write_json(updates_path, updates)
        env = os.environ.copy()
        env.update({
            "CLUSTER_SEARCH_SEED": str(task["seed"]),
            "CLUSTER_RETAIN_COLUMNS": "1" if task["retain_columns"] else "0",
            "CLUSTER_CONCURRENT_MIP": str(task.get("concurrent_mip", 1)),
            "CLUSTER_CANCEL_PENALTY_MULTIPLIER": str(task.get("cancel_penalty_multiplier", 1)),
            "CLUSTER_COMPACT_MIP": "1" if task.get("compact_mip", False) else "0",
            "CLUSTER_CREW_AWARE_START": "1" if task.get("crew_aware_start", False) else "0",
            "CLUSTER_POLISH_INCUMBENT": "1" if task.get("polish_incumbent", False) else "0",
            "CLUSTER_TARGETED_RECOVERY": "1" if task.get("targeted_recovery", False) else "0",
            "CLUSTER_GLOBAL_RECOVERY": "1" if task.get("global_recovery", False) else "0",
            "CLUSTER_FOCUSED_CANCELLATION": "1" if task.get("focused_cancellation", False) else "0",
            "CLUSTER_CANCELLATION_FIRST_MAIN": "1" if task.get("cancellation_first_main", False) else "0",
            "CLUSTER_POOL_AUDIT": "1" if task.get("pool_audit", False) else "0",
            "CLUSTER_COUPLED_POOL": "1" if task.get("coupled_pool", False) else "0",
            "CLUSTER_LP_CONVERGENCE": "1" if task.get("lp_convergence", False) else "0",
            "CLUSTER_PRICING_RELAX": task.get("pricing_relax", ""),
            "CLUSTER_PRICER_DIAG": "1" if task.get("pricer_diag", False) else "0",
            "CLUSTER_DRIVER_PRICER_OPEN": "1" if task.get("driver_pricer_open", False) else "0",
            "CLUSTER_DRIVER_PATH_FIX": "1" if task.get("driver_path_fix", False) else "0",
            "CLUSTER_EXACT_GFP_START": "1" if task.get("exact_gfp_start", False) else "0",
            "CLUSTER_GFP_REPO_CREW": "1" if task.get("gfp_repo_crew", False) else "0",
            "CLUSTER_GFP_DRIVER_REUSE": "1" if task.get("gfp_driver_reuse", False) else "0",
            "CLUSTER_PRICER_WORKERS": str(task.get("pricer_workers", 1)),
            "CLUSTER_INTEGRATED_NOTEBOOK": task.get("integrated_notebook", BASELINE_NOTEBOOK),
            "CLUSTER_DRIVERS_NOTEBOOK": task.get("drivers_notebook", OPEN_DRIVERS_NOTEBOOK),
            "CLUSTER_DRIVERS_UPDATES": json.dumps(task.get("drivers_updates") or {}),
            "CLUSTER_NOTEBOOK_UPDATES": json.dumps(task.get("notebook_updates") or {}),
            "CLUSTER_PIPELINE_DEADLINE": (
                str(time.time() + max(0.0, task["pipeline_budget_s"]
                                     - (time.perf_counter() - started)))
                if task.get("pipeline_budget_s") else ""
            ),
            "CLUSTER_GFP_STATIONARY_CREW": "1" if task.get("gfp_stationary_crew", False) else "0",
            "CLUSTER_LP_LOG": str(workspace / "lp_solver.log"),
            "CLUSTER_MIP_LOG": str(workspace / "mip_solver.log"),
            "PYTHONUNBUFFERED": "1",
            "PYTHONHASHSEED": "0",
        })
        with (workspace / "pipeline.log").open("w", encoding="utf-8") as log:
            # GNU timeout owns a process group, so expiry kills notebook children
            # as well as their parent. Never publish a timed-out partial run.
            command = [
                sys.executable, str(workspace / "_nb_runner.py"),
                str(workspace / "Integrated_all.ipynb"), str(updates_path),
                str(workspace / "results" / "Integrated_all.executed.ipynb"), "0",
                str(workspace / "results" / "integrated_metrics.json"),
            ]
            if task.get("pipeline_budget_s"):
                remaining = (
                    float(env["CLUSTER_PIPELINE_DEADLINE"])
                    + (hard_limit_s(task) - task["pipeline_budget_s"]) - time.time() - 3.0
                )
                if remaining <= 0:
                    raise TimeoutError("Pipeline budget exhausted during worker preparation.")
                command = ["timeout", "--signal=KILL", f"{remaining:.3f}s", *command]
            subprocess.run(
                command,
                cwd=workspace, env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        status["metrics"] = candidate_metrics(
            workspace, task["instance"], task.get("integrated_notebook", BASELINE_NOTEBOOK),
            task.get("graph_size", 100),
        )
        overrun = time.perf_counter() - started - (task.get("pipeline_budget_s") or float("inf"))
        if overrun > 0:
            if not task.get("soft_budget"):
                raise TimeoutError("Pipeline including validation exceeded its wall-time budget.")
            status["over_budget_s"] = overrun
        status["ok"] = True
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        status["elapsed_s"] = time.perf_counter() - started
        write_json(workspace / "status.json", status)


def select_winners(manifest: dict, statuses: list[dict]) -> tuple[dict, list[dict]]:
    winners = {}
    failures = []
    for index, task in enumerate(manifest["tasks"]):
        status = statuses[index]
        if not status.get("ok"):
            failures.append({"task_index": index, **task, "error": status.get("error", "Missing status")})
            continue
        if status["task_index"] != index or any(
            status[key] != task[key] for key in ("instance", "seed", "retain_columns", "name")
        ) or status.get("concurrent_mip", 1) != task.get("concurrent_mip", 1) or (
            status.get("gfp_stationary_crew", False) != task.get("gfp_stationary_crew", False)
        ) or status.get("cancel_penalty_multiplier", 1) != task.get("cancel_penalty_multiplier", 1) or (
            status.get("compact_mip", False) != task.get("compact_mip", False)
        ) or (
            status.get("crew_aware_start", False) != task.get("crew_aware_start", False)
        ) or (
            status.get("polish_incumbent", False) != task.get("polish_incumbent", False)
        ) or (
            status.get("targeted_recovery", False) != task.get("targeted_recovery", False)
        ) or (
            status.get("global_recovery", False) != task.get("global_recovery", False)
        ) or (
            status.get("focused_cancellation", False) != task.get("focused_cancellation", False)
        ) or (
            status.get("cancellation_first_main", False) != task.get("cancellation_first_main", False)
        ) or (
            status.get("pool_audit", False) != task.get("pool_audit", False)
        ) or (
            status.get("coupled_pool", False) != task.get("coupled_pool", False)
        ) or (
            status.get("lp_convergence", False) != task.get("lp_convergence", False)
        ) or (
            status.get("pricing_relax", "") != task.get("pricing_relax", "")
        ) or (
            status.get("pricer_diag", False) != task.get("pricer_diag", False)
        ) or (
            status.get("driver_pricer_open", False) != task.get("driver_pricer_open", False)
        ) or (
            status.get("driver_path_fix", False) != task.get("driver_path_fix", False)
        ) or (
            status.get("exact_gfp_start", False) != task.get("exact_gfp_start", False)
        ) or (
            status.get("gfp_repo_crew", False) != task.get("gfp_repo_crew", False)
        ) or (
            status.get("gfp_driver_reuse", False) != task.get("gfp_driver_reuse", False)
        ) or (
            status.get("pricer_workers", 1) != task.get("pricer_workers", 1)
        ) or (
            status.get("integrated_notebook", BASELINE_NOTEBOOK)
            != task.get("integrated_notebook", BASELINE_NOTEBOOK)
        ) or (
            status.get("drivers_notebook", OPEN_DRIVERS_NOTEBOOK)
            != task.get("drivers_notebook", OPEN_DRIVERS_NOTEBOOK)
        ) or (
            status.get("pipeline_budget_s") != task.get("pipeline_budget_s")
        ):
            raise ValueError("Candidate status does not match its manifest.")
        incumbent = winners.get(task["instance"])
        rank = (status["metrics"]["n_canceled"], status["metrics"]["objective_value"], index)
        if incumbent is None or rank < incumbent[0]:
            winners[task["instance"]] = (rank, status)
    return {instance: status for instance, (_, status) in winners.items()}, failures


def aggregate(manifest_path: Path) -> bool:
    import pandas as pd

    manifest = load_manifest(manifest_path)
    statuses = []
    for index, task in enumerate(manifest["tasks"]):
        workspace = manifest_path.parent / "workers" / f"{index:04d}"
        path = workspace / "status.json"
        status = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"ok": False}
        if status.get("ok"):
            # Check the exports again rather than trusting a success flag alone.
            status["metrics"] = candidate_metrics(
                workspace, task["instance"], task.get("integrated_notebook", BASELINE_NOTEBOOK),
                task.get("graph_size", 100),
            )
        statuses.append(status)
    winners, failures = select_winners(manifest, statuses)
    expected = {t["instance"] for t in manifest["tasks"]}
    missing = sorted(expected - set(winners))
    output = ROOT / "results" / "cluster_portfolio" / manifest["run_id"]
    output.mkdir(parents=True, exist_ok=False)
    for index, task in enumerate(manifest["tasks"]):
        workspace = manifest_path.parent / "workers" / f"{index:04d}"
        logs = [
            workspace / name for name in ("pipeline.log", "mip_solver.log", "lp_solver.log")
        ]
        logs.extend((workspace / "batch_runs" / task["instance"]).glob("*.executed.ipynb.log"))
        logs.extend((workspace / "results").glob("*.executed.ipynb.log"))
        for path in logs:
            if path.is_file():
                destination = output / "logs" / f"{index:04d}" / path.relative_to(workspace)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
    summary = {
        **manifest, "failures": failures, "missing_instances": missing, "winners": winners,
        "total_search_elapsed_s": sum(s.get("elapsed_s", 0) for s in statuses),
        "comparison_to_standard": [
            {
                "instance": status["instance"],
                "standard_cancellations": status["metrics"]["n_canceled"],
                "winner_cancellations": winners[status["instance"]]["metrics"]["n_canceled"],
                "standard_objective": status["metrics"]["objective_value"],
                "winner_objective": winners[status["instance"]]["metrics"]["objective_value"],
            }
            for status in statuses if status.get("ok") and status["name"] == "standard"
        ],
    }
    write_json(output / "summary.json", summary)
    solutions = output / "solutions"
    solutions.mkdir()
    sheets: dict[str, list] = {}
    for instance, status in sorted(winners.items()):
        workspace = manifest_path.parent / "workers" / f"{status['task_index']:04d}"
        workbook = workspace / "results" / "solutions" / f"Solution_Integrated_Joint_Fast_{instance}.xlsx"
        shutil.copy2(workbook, solutions / workbook.name)
        partial = workspace / "results" / "partial_results" / f"{instance}.json"
        shutil.copy2(partial, output / partial.name)
        combined = list((workspace / "results").glob("Integrated_all_Instances_results_*.xlsx"))
        if len(combined) != 1:
            raise ValueError(f"Expected one fresh combined workbook for {instance}, found {len(combined)}.")
        for name, frame in pd.read_excel(combined[0], sheet_name=None).items():
            if name == "Pairing":
                frame = frame[frame["loco_instance"] == f"{instance}.json"]
            elif name == "Results":
                frame = frame[frame["loco_instance"] == f"{instance}.json"]
            frame = frame.copy()
            frame["portfolio_search"] = status["name"]
            frame["portfolio_seed"] = status["seed"]
            sheets.setdefault(name, []).append(frame)
    if winners:
        with pd.ExcelWriter(output / "Integrated_all_portfolio_results.xlsx", engine="openpyxl") as writer:
            for name, frames in sheets.items():
                pd.concat(frames, ignore_index=True).to_excel(writer, sheet_name=name, index=False)
            pd.DataFrame([
                {**{k: s[k] for k in ("instance", "name", "seed", "retain_columns")},
                 "concurrent_mip": s.get("concurrent_mip", 1),
                 "cancel_penalty_multiplier": s.get("cancel_penalty_multiplier", 1),
                 "compact_mip": s.get("compact_mip", False),
                 "crew_aware_start": s.get("crew_aware_start", False),
                 "polish_incumbent": s.get("polish_incumbent", False),
                 "targeted_recovery": s.get("targeted_recovery", False),
                 "global_recovery": s.get("global_recovery", False),
                 "focused_cancellation": s.get("focused_cancellation", False),
                 "cancellation_first_main": s.get("cancellation_first_main", False),
                 "pool_audit": s.get("pool_audit", False),
                 "coupled_pool": s.get("coupled_pool", False),
                 "lp_convergence": s.get("lp_convergence", False),
                 "pricing_relax": s.get("pricing_relax", ""),
                 "pricer_diag": s.get("pricer_diag", False),
                 "driver_pricer_open": s.get("driver_pricer_open", False),
                 "driver_path_fix": s.get("driver_path_fix", False),
                 "exact_gfp_start": s.get("exact_gfp_start", False),
                 "gfp_repo_crew": s.get("gfp_repo_crew", False),
                 "gfp_driver_reuse": s.get("gfp_driver_reuse", False),
                 "pricer_workers": s.get("pricer_workers", 1),
                 "integrated_notebook": s.get("integrated_notebook", BASELINE_NOTEBOOK),
                 "drivers_notebook": s.get("drivers_notebook", OPEN_DRIVERS_NOTEBOOK),
                 "pipeline_budget_s": s.get("pipeline_budget_s"),
                 "gfp_stationary_crew": s.get("gfp_stationary_crew", False), **s["metrics"]}
                for s in statuses if s.get("ok")
            ]).to_excel(writer, sheet_name="Searches", index=False)
            pd.DataFrame(summary["comparison_to_standard"]).to_excel(
                writer, sheet_name="Comparison", index=False
            )
    print(f"Portfolio results: {output}")
    if failures or missing:
        print(f"Portfolio incomplete: {len(failures)} failed/missing searches; missing instances: {missing}",
              file=sys.stderr)
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--instances", default="all", help="Comma-separated IDs or all (default)")
    prep.add_argument("--searches", default=DEFAULT_SEARCHES,
                      help="Comma-separated standard,diverse,diverse-retained,concurrent,"
                           "cancel-focused,standard-seed-2,compact,compact-crew,"
                           "compact-crew-polish,compact-crew-recovery,"
                           "compact-crew-fast,global-recovery-fast,focused-cancel-fast,baseline-cancel-fast,"
                           "pool-audit-fast,coupled-pool-fast,lp-convergence,relax-labels-fast,"
                           "relax-deadhead-fast,relax-both-fast,pricer-diag-fast,pricer-open-fast,"
                           "pricer-fix-fast,pricer-fix-open-fast,parallel-fix-fast,parallel-fix-open-fast,"
                           "duty-start-fast,duty-start-exact-fast,duty-start-repo-crew-fast,"
                           "duty-start-reuse-fast,duty-start-reuse-crew-fast,integrated-baseline-fast,"
                           "integrated-buy-time-fast,integrated-maintenance-fast,sequential-fast or all "
                           f"(default {DEFAULT_SEARCHES}; old serial portfolio: {SERIAL_PORTFOLIO})")
    worker = sub.add_parser("worker")
    worker.add_argument("manifest", type=Path)
    worker.add_argument("index", type=int)
    combine = sub.add_parser("aggregate")
    combine.add_argument("manifest", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(ROOT, args.instances, args.searches))
    elif args.command == "worker":
        run_worker(args.manifest.resolve(), args.index)
    elif not aggregate(args.manifest.resolve()):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
