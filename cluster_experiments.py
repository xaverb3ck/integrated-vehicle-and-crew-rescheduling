"""Docu experiments on the WU cluster; run --help for the commands.

Every experiment runs the full pipeline per instance (locomotive_rescheduling.ipynb, a driver
notebook, then the solver notebook) through Integrated_all and cluster_portfolio's
isolated worker. Integrated_* and sequential runs build driver paths with
drivers_return_required.ipynb (duties return to the end station; 9 h day / 8 h night driving);
the open-ended open-duty runs use drivers_open_duty.ipynb. TIME_LIMIT_PERCENTAGE rho gives each
instance a total budget of 300 * rho seconds, including preprocessing. A run that
finishes slightly late is still reported (column over_budget_s); only a run that
exceeds the budget by more than half of it (at least 120 s) is killed and failed.

Studies (all instances in validation/single_type, S01-S20 by default):
  runtime      Integrated_Baseline_Clean and sequential, rho 0.25, 0.5, 1, 1.5, 2.5
  graph-size   both approaches at GRAPH_SIZE_PERCENTAGE 75 and 50, rho 1
               (graph size 100 is the runtime study's rho 1 run)
  buy-time     Integrated_Buy_Time _Clean, 0.5 h bridge, 30-minute budget (rho 6): commit mode
               (fix the window of the verified whole-horizon start) and the greedy bridge
  maintenance  Integrated_Loco_Maintenance and sequential with MAINT_ENABLED, rho 1
  open-ended   Integrated_Open_Duty (drivers need not return; initial repositioning
               counts toward the 12-hour shift), without and with maintenance, rho 1;
               each with the notebooks' driving limits and with 9 h day / 8 h night ("-9h")
  ablation     Integrated_Baseline_Clean at rho 1, leaving out one component per run: seeding
               with the pre-generated paths, GFP, bootstrap rounds, joint pricing, the
               residual-cancellation rescues, and the start repair (the baseline is runtime rho 1)
  runtime-cg   Integrated_Baseline_Clean at rho 0.25, 0.5, 1.5, 2.5 with the 40 s column-generation
                 budget scaled by rho (the rho 1 run is the runtime baseline)
  cap180       open-ended Integrated_Open_Duty (12 h duties, no 9 h driving limit, no
                 maintenance) at rho 1 with the driver status of Driver_Status_cap180
  reduced      Integrated_Baseline_Clean at rho 1 without seeding, bootstrap rounds and joint
               pricing together (the components whose single removal did not hurt)

Integrated runs use the five-minute cluster settings (compact crew-aware MIP start,
exact greedy start, greedy driver reuse); sequential runs sequential_ColCost_LPcontig
with Integrated_Baseline_Clean's driver rules. Tasks run one at a time (the WLS
academic license allows two sessions, and one pipeline can hold more than one).

Run on the cluster:
    bash submit_cluster_experiments.sh                       # everything
    bash submit_cluster_experiments.sh --studies runtime     # one study
    bash submit_cluster_experiments.sh --instances S01,S02 --studies runtime,maintenance
    bash submit_cluster_experiments.sh --retry results/cluster_experiments/<run-id>/summary.json
                                                              # only that batch's failed runs
Results: results/cluster_experiments/<run-id>/experiments_results.xlsx
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import cluster_portfolio as cp

ROOT = Path(__file__).resolve().parent
BASE_BUDGET_S = 300.0
RUNTIME_RHOS = (0.25, 0.5, 1, 1.5, 2.5)
# The timed CG loop gets 40 s at rho 1; runtime-cg scales it with rho (rho 1 is the baseline).
CG_BASE_TIME_S = 40.0
RUNTIME_CG_RHOS = (0.25, 0.5, 1.5, 2.5)
GRAPH_SIZES = (75, 50)
BUY_TIME_BRIDGE_HOURS = 0.5
BUY_TIME_RHO = 6
STUDIES = ("runtime", "graph-size", "buy-time", "maintenance", "open-ended", "ablation", "reduced", "runtime-cg", "cap180")
# Leave-one-out switches of Integrated_Baseline_Clean.
ABLATIONS = {
    "no-seed": {"SEED_PREGENERATED_PATHS": False},
    "no-gfp": {"_GFP_MULTISTART_K": 0},
    "no-bootstrap": {"BOOTSTRAP_ROUNDS": 0},
    "no-joint-pricing": {"JOINT_PRICING": False},
    "no-rescue": {"RESCUE_HEURISTICS": False},
    "no-start-repair": {"START_REPAIR": False},
}
# Combination of the components whose removal did not increase cancellations.
REDUCED = {
    "no-seed-bootstrap-joint": {
        **ABLATIONS["no-seed"], **ABLATIONS["no-bootstrap"], **ABLATIONS["no-joint-pricing"],
    },
}
OPEN_ENDED_NOTEBOOK = "Integrated_Open_Duty.ipynb"
# Documented driving limits (9 h day, 8 h night) for the open-ended "-9h" variants.
DRIVE_9H_PATHS = {"MAX_DRIVING_DAY_S": 9 * 3600, "MAX_DRIVING_NIGHT_S": 8 * 3600}
DRIVE_9H_SOLVER = {"MAX_DRIVE_DAY": 9 * 3600, "MAX_DRIVE_NIGHT": 8 * 3600}
# SLURM time per task beyond the hard pipeline limit: queue-free setup, license
# check, snapshot extraction, validation, and Python start-up.
SLURM_OVERHEAD_S = 600

INTEGRATED_SETTINGS = {
    "seed": 0, "retain_columns": False, "concurrent_mip": 1, "compact_mip": True,
    "crew_aware_start": True, "exact_gfp_start": True, "gfp_driver_reuse": True,
}
SEQUENTIAL_SETTINGS = {"seed": 0, "retain_columns": False, "concurrent_mip": 1}
APPROACHES = {
    "integrated": ("Integrated_Baseline_Clean.ipynb", INTEGRATED_SETTINGS),
    "sequential": (cp.SEQUENTIAL_NOTEBOOK, SEQUENTIAL_SETTINGS),
}


def experiment(name: str, study: str, approach: str, notebook: str, settings: dict,
               rho: float, graph_size: int = 100, updates: dict | None = None,
               drivers_notebook: str = cp.RETURNING_DRIVERS_NOTEBOOK,
               drivers_updates: dict | None = None) -> dict:
    return {
        "name": name, "study": study, "approach": approach, **settings,
        "integrated_notebook": notebook, "drivers_notebook": drivers_notebook,
        "drivers_updates": drivers_updates or {},
        "rho": rho, "graph_size": graph_size,
        "pipeline_budget_s": BASE_BUDGET_S * rho, "soft_budget": True,
        "notebook_updates": {"TIME_LIMIT_PERCENTAGE": rho, **(updates or {})},
    }


def experiments(studies: tuple[str, ...] = STUDIES) -> list[dict]:
    configs = []
    if "runtime" in studies:
        configs += [
            experiment(f"{approach}-rho{rho:g}", "runtime", approach, notebook, settings, rho)
            for approach, (notebook, settings) in APPROACHES.items()
            for rho in RUNTIME_RHOS
        ]
    if "graph-size" in studies:
        configs += [
            experiment(f"{approach}-graph{size}", "graph-size", approach, notebook, settings, 1, size)
            for approach, (notebook, settings) in APPROACHES.items()
            for size in GRAPH_SIZES
        ]
    if "buy-time" in studies:
        # Commit mode (default) fixes the window part of the verified whole-horizon
        # start; the greedy bridge is kept for comparison.
        configs += [
            experiment(
                f"integrated-buy-time{'-greedy' if mode == 'greedy' else ''}"
                f"-{BUY_TIME_BRIDGE_HOURS:g}h-rho{BUY_TIME_RHO:g}", "buy-time",
                "integrated", "Integrated_Buy_Time _Clean.ipynb", INTEGRATED_SETTINGS, BUY_TIME_RHO,
                updates={"BRIDGE_ENABLE": True, "BRIDGE_MODE": mode, "BRIDGE_HOURS": BUY_TIME_BRIDGE_HOURS},
            )
            for mode in ("commit", "greedy")
        ]
    if "maintenance" in studies:
        configs += [
            experiment("integrated-maintenance", "maintenance", "integrated",
                       "Integrated_Loco_Maintenance.ipynb", INTEGRATED_SETTINGS, 1,
                       updates={"MAINT_ENABLED": True}),
            experiment("sequential-maintenance", "maintenance", "sequential",
                       cp.SEQUENTIAL_NOTEBOOK, SEQUENTIAL_SETTINGS, 1,
                       updates={"MAINT_ENABLED": True}),
        ]
    if "open-ended" in studies:
        # Integrated_Open_Duty: non-returning duties; the shift clock starts with
        # the initial repositioning (driver_duty's default "travel" rule), unlike the
        # Duty_Start copy. Its maintenance switch equals Integrated_Open_Duty_Maintenance_Clean.
        # Default driving limits: 12 h day / 9.6 h night in the driver paths and none in
        # the solver; the "-9h" variants enforce the documented 9 h day / 8 h night in both.
        configs += [
            experiment(f"open-ended{'-9h' if drive9 else ''}{'-maintenance' if maint else ''}",
                       "open-ended", "integrated", OPEN_ENDED_NOTEBOOK, INTEGRATED_SETTINGS, 1,
                       updates={"MAINT_ENABLED": maint, **(DRIVE_9H_SOLVER if drive9 else {})},
                       drivers_notebook=cp.OPEN_DRIVERS_NOTEBOOK,
                       drivers_updates=DRIVE_9H_PATHS if drive9 else None)
            for drive9 in (False, True)
            for maint in (False, True)
        ]
    if "ablation" in studies:
        configs += [
            experiment(f"integrated-{name}", "ablation", "integrated",
                       "Integrated_Baseline_Clean.ipynb", INTEGRATED_SETTINGS, 1, updates=updates)
            for name, updates in ABLATIONS.items()
        ]
    if "reduced" in studies:
        configs += [
            experiment(f"integrated-{name}", "reduced", "integrated",
                       "Integrated_Baseline_Clean.ipynb", INTEGRATED_SETTINGS, 1, updates=updates)
            for name, updates in REDUCED.items()
        ]
    if "runtime-cg" in studies:
        configs += [
            experiment(f"integrated-cg-rho{rho:g}", "runtime-cg", "integrated",
                       "Integrated_Baseline_Clean.ipynb", INTEGRATED_SETTINGS, rho,
                       updates={"CG_TIME_LIMIT_S": CG_BASE_TIME_S * rho})
            for rho in RUNTIME_CG_RHOS
        ]
    if "cap180" in studies:
        configs.append(experiment(
            "open-ended-cap180", "cap180", "integrated", OPEN_ENDED_NOTEBOOK, INTEGRATED_SETTINGS, 1,
            updates={"MAINT_ENABLED": False}, drivers_notebook=cp.OPEN_DRIVERS_NOTEBOOK,
            drivers_updates={"DRIVER_STATUS_DIR": "Driver_Status_cap180"}))
    return configs


def group_priority(hard_limit: float) -> tuple:
    """Five-minute runs (baseline, graph size, maintenance) first, then by length."""
    return (hard_limit != cp.hard_limit_s({"pipeline_budget_s": BASE_BUDGET_S, "soft_budget": True}),
            hard_limit)


def prepare(root: Path, instances: str, studies: str, retry: Path | None = None) -> Path:
    if retry is not None:
        return prepare_retry(root, retry)
    selected_studies = STUDIES if studies == "all" else tuple(studies.split(","))
    unknown = set(selected_studies) - set(STUDIES)
    if unknown or len(set(selected_studies)) != len(selected_studies):
        raise ValueError(f"Select unique studies from {', '.join(STUDIES)}, or all.")
    selected = cp.select_instances(root, instances)
    tasks = [
        {"instance": instance, **config}
        for config in sorted(experiments(selected_studies),
                             key=lambda c: group_priority(cp.hard_limit_s(c)))
        for instance in selected
    ]
    return cp.write_run(root, tasks, {"kind": "experiments", "studies": list(selected_studies)})


def prepare_retry(root: Path, summary_path: Path) -> Path:
    """Rerun exactly the failed (experiment, instance) runs of an earlier batch."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    pairs = list(dict.fromkeys((f["experiment"], f["instance"]) for f in summary.get("failures", [])))
    if not pairs:
        raise ValueError(f"No failed runs in {summary_path}")
    configs = {config["name"]: config for config in experiments(STUDIES)}
    unknown = sorted({name for name, _ in pairs} - set(configs))
    if unknown:
        raise ValueError(f"Unknown experiments in {summary_path}: {unknown}")
    cp.select_instances(root, ",".join(dict.fromkeys(instance for _, instance in pairs)))
    tasks = sorted(
        ({"instance": instance, **configs[name]} for name, instance in pairs),
        key=lambda task: group_priority(cp.hard_limit_s(task)),
    )
    studies = list(dict.fromkeys(task["study"] for task in tasks))
    return cp.write_run(root, tasks, {
        "kind": "experiments", "studies": studies, "retry_of": summary.get("run_id"),
    })


def slurm_time(seconds: float) -> str:
    minutes = math.ceil(seconds / 60.0)
    return f"{minutes // 60:02d}:{minutes % 60:02d}:00"


def index_ranges(indices: list[int]) -> str:
    parts, start = [], None
    for position, index in enumerate(indices):
        if start is None:
            start = index
        if position + 1 == len(indices) or indices[position + 1] != index + 1:
            parts.append(str(start) if start == index else f"{start}-{index}")
            start = None
    return ",".join(parts)


def groups(manifest: dict) -> list[tuple[str, str]]:
    """(SLURM time, array index list) per hard time limit, in submission order."""
    by_limit: dict[float, list[int]] = {}
    for index, task in enumerate(manifest["tasks"]):
        by_limit.setdefault(cp.hard_limit_s(task), []).append(index)
    return [
        (slurm_time(limit + SLURM_OVERHEAD_S), index_ranges(sorted(indices)))
        for limit, indices in sorted(by_limit.items(), key=lambda item: group_priority(item[0]))
    ]


def task_row(index: int, task: dict, status: dict) -> dict:
    metrics = status.get("metrics") or {}
    total = metrics.get("n_productive_total")
    canceled = metrics.get("n_canceled")
    return {
        "task_index": index, "study": task["study"], "experiment": task["name"],
        "approach": task["approach"], "notebook": task["integrated_notebook"],
        "drivers_notebook": task.get("drivers_notebook", cp.OPEN_DRIVERS_NOTEBOOK),
        "instance": task["instance"], "rho": task["rho"], "graph_size": task["graph_size"],
        "budget_s": task["pipeline_budget_s"], "ok": bool(status.get("ok")),
        "n_canceled": canceled, "n_productive_total": total,
        "cancellation_rate": canceled / total if status.get("ok") and total else None,
        "objective": metrics.get("objective_value"), "mip_gap": metrics.get("mip_gap"),
        "pipeline_duration_s": metrics.get("pipeline_duration_s"),
        "worker_elapsed_s": status.get("elapsed_s"),
        "over_budget_s": status.get("over_budget_s", 0.0) if status.get("ok") else None,
        "error": status.get("error", "" if status.get("ok") else "Missing status"),
    }


def aggregate(manifest_path: Path) -> bool:
    import pandas as pd

    manifest = cp.load_manifest(manifest_path)
    output = ROOT / "results" / "cluster_experiments" / manifest["run_id"]
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, task in enumerate(manifest["tasks"]):
        workspace = manifest_path.parent / "workers" / f"{index:04d}"
        path = workspace / "status.json"
        status = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"ok": False}
        if status.get("ok"):
            try:
                # Check the exports again rather than trusting a success flag alone.
                status["metrics"] = cp.candidate_metrics(
                    workspace, task["instance"], task["integrated_notebook"], task["graph_size"]
                )
            except Exception as exc:
                status = {**status, "ok": False, "error": f"Revalidation failed: {type(exc).__name__}: {exc}"}
        rows.append(task_row(index, task, status))
        destination = output / "runs" / task["name"]
        logs = [workspace / name for name in ("pipeline.log", "mip_solver.log", "lp_solver.log", "status.json")]
        logs += list((workspace / f"batch_runs{cp.graph_suffix(task['graph_size'])}" / task["instance"])
                     .glob("*.executed.ipynb.log"))
        for log in logs:
            if log.is_file():
                target = destination / "logs" / task["instance"] / log.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(log, target)
        if status.get("ok"):
            workbook = workspace / "results" / "solutions" / f"Solution_Integrated_Joint_Fast_{task['instance']}.xlsx"
            (destination / "solutions").mkdir(parents=True, exist_ok=True)
            shutil.copy2(workbook, destination / "solutions" / f"Solution_{task['name']}_{task['instance']}.xlsx")

    runs = pd.DataFrame(rows)
    ok = runs[runs["ok"]]
    summary = (
        runs.groupby(["study", "experiment", "approach", "rho", "graph_size"], sort=False)
        .agg(instances=("instance", "count"), succeeded=("ok", "sum"))
        .join(ok.groupby("experiment").agg(
            total_canceled=("n_canceled", "sum"), mean_cancellation_rate=("cancellation_rate", "mean"),
            mean_pipeline_s=("pipeline_duration_s", "mean"), total_objective=("objective", "sum"),
            runs_over_budget=("over_budget_s", lambda s: int((s > 0).sum())),
            max_over_budget_s=("over_budget_s", "max"),
        ), on="experiment")
        .reset_index()
    )
    order = list(dict.fromkeys(runs["experiment"]))
    cancellations = ok.pivot(index="instance", columns="experiment", values="n_canceled").reindex(columns=order)
    times = ok.pivot(index="instance", columns="experiment", values="pipeline_duration_s").reindex(columns=order)
    comparison = []
    for (study, rho, graph_size), part in ok[ok["study"].isin(["runtime", "graph-size"])].groupby(
            ["study", "rho", "graph_size"]):
        both = part.pivot(index="instance", columns="approach", values="n_canceled")
        if {"integrated", "sequential"} <= set(both.columns):
            for instance, values in both.iterrows():
                if values.notna().all():
                    comparison.append({
                        "study": study, "rho": rho, "graph_size": graph_size, "instance": instance,
                        "integrated": values["integrated"], "sequential": values["sequential"],
                        "delta": values["integrated"] - values["sequential"],
                        "relative_delta": ((values["integrated"] - values["sequential"]) / values["sequential"]
                                           if values["sequential"] else None),
                    })
    with pd.ExcelWriter(output / "experiments_results.xlsx", engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        cancellations.to_excel(writer, sheet_name="Cancellations")
        times.to_excel(writer, sheet_name="Pipeline time")
        pd.DataFrame(comparison).to_excel(writer, sheet_name="Integrated vs sequential", index=False)
        runs.to_excel(writer, sheet_name="Runs", index=False)
    failures = runs[~runs["ok"]]
    cp.write_json(output / "summary.json", {
        **{key: manifest[key] for key in ("run_id", "commit", "studies")},
        "tasks": len(runs), "succeeded": int(runs["ok"].sum()),
        "failures": failures[["task_index", "experiment", "instance", "error"]].to_dict("records"),
    })
    print(f"Experiment results: {output}")
    if len(failures):
        print(f"{len(failures)} of {len(runs)} runs failed; see Runs sheet and summary.json.", file=sys.stderr)
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--instances", default="all", help="Comma-separated IDs or all (default)")
    prep.add_argument("--studies", default="all", help=f"Comma-separated {','.join(STUDIES)} or all (default)")
    prep.add_argument("--retry", type=Path, help="summary.json of an earlier batch: rerun only its failed runs")
    show = sub.add_parser("groups", help="Print '<slurm time> <array indices>' per submission group")
    show.add_argument("manifest", type=Path)
    combine = sub.add_parser("aggregate")
    combine.add_argument("manifest", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(ROOT, args.instances, args.studies, args.retry and args.retry.resolve()))
    elif args.command == "groups":
        for time_limit, indices in groups(cp.load_manifest(args.manifest.resolve())):
            print(time_limit, indices)
    elif not aggregate(args.manifest.resolve()):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
