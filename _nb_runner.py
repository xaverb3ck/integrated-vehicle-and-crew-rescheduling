"""Standalone notebook runner used by Integrated_all.ipynb.

Runs ONE notebook in its own Python process so that all of its memory
(especially large Gurobi allocations) is fully reclaimed by the OS when the
process exits. This prevents the cross-instance memory accumulation that made
the in-process batch die with `GurobiError: Out of memory` partway through.

Usage:
    python _nb_runner.py <notebook_path> <updates_json_path|""> \
        <output_path> <silent:0|1> <metrics_out_path>

The script prints a ``__NB_CELL__ idx/n`` marker before each
code cell so the parent can show live progress, then writes extracted metrics
as JSON to <metrics_out_path>. A non-zero exit code signals failure; the parent
captures the traceback from stdout/stderr. Fresh Python output is saved to a
sidecar .log even in silent mode. Executed notebooks contain fresh output tails,
cell timings, and failures, never stale outputs from their source notebooks.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import sys
import time
import traceback


def _source_to_text(source_obj: object) -> str:
    if isinstance(source_obj, list):
        return "".join(source_obj)
    return str(source_obj)


def patch_variable_assignments(notebook: dict, updates: dict) -> None:
    found = {name: False for name in updates}
    cells = notebook.get("cells", [])

    for cell in cells:
        if cell.get("cell_type") != "code":
            continue

        lines = _source_to_text(cell.get("source", "")).splitlines()
        changed = False

        for i, line in enumerate(lines):
            for name, value in updates.items():
                pattern = rf"^(\s*){re.escape(name)}\s*=.*$"
                match = re.match(pattern, line)
                if match:
                    indent = match.group(1)
                    lines[i] = f"{indent}{name} = {value!r}"
                    found[name] = True
                    changed = True

        if changed:
            cell["source"] = "\n".join(lines)

    missing = [name for name, seen in found.items() if not seen]
    if missing:
        prelude_lines = [f"{name} = {updates[name]!r}" for name in missing]
        prelude_cell = {
            "cell_type": "code",
            "metadata": {},
            "source": "\n".join(prelude_lines),
            "outputs": [],
            "execution_count": None,
        }
        cells.insert(0, prelude_cell)


def _safe_attr(obj: object, name: str):
    try:
        return getattr(obj, name, None)
    except Exception:
        return None


def extract_metrics(exec_globals: dict) -> dict:
    metrics: dict = {}

    direct = [
        "num_locomotives",
        "num_trips",
        "num_productive_trips",
        "num_driver_paths",
        "cg_final_lp_obj",
        "phase1_start_cancellations",
        "final_cnc",
        "n_canceled",
        "mip_time",
        "cg_iter",
        "cg_started_iterations",
        "cg_completed_iterations",
        "cg_search_metrics",
        "pool_lp_before_status",
        "pool_lp_before_bound",
        "pool_lp_after_status",
        "pool_lp_after_bound",
        "pool_lp_filter_delta",
        "lp_bound_rounds",
        "lp_bound_first",
        "lp_bound_last",
        "lp_bound_min",
        "dhstart_uncrewed",
        "DUTY_START_RULE",
        "availability_converted",
        "start_edges_removed",
        "start_edges_added",
        "drv_pricer_calls",
        "drv_pricer_drivers",
        "drv_pricer_priced",
        "drv_pricer_skipped_budget",
        "drv_pricer_skipped_sigma",
        "drv_pricer_skipped_bound",
        "drv_pricer_negative_rc",
        "drv_pricer_filtered",
        "drv_pricer_returned",
        "drv_pricer_admitted",
        "drv_pricer_worker_failed",
        "drv_pricer_workers",
        "phase1_start_cnc",
        "SOLVER_THREADS",
        "CLUSTER_SEARCH_SEED",
        "CLUSTER_RETAIN_COLUMNS",
        "MAINT_ENABLED",
        "maint_filter_stats",
    ]
    for name in direct:
        if name in exec_globals:
            metrics[name] = exec_globals[name]
    for name in ("drop_z", "drop_y", "_dive_vars_rm"):
        if name in exec_globals:
            metrics[name + "_count"] = len(exec_globals[name])

    m_final = exec_globals.get("m_final")
    if m_final is not None:
        metrics["mip_status"] = _safe_attr(m_final, "Status")
        metrics["sol_count"] = _safe_attr(m_final, "SolCount")
        metrics["objective_value"] = _safe_attr(m_final, "ObjVal")
        metrics["objective_bound"] = _safe_attr(m_final, "ObjBound")
        metrics["mip_gap"] = _safe_attr(m_final, "MIPGap")
        metrics["integrated_runtime_sec"] = _safe_attr(m_final, "Runtime")
        metrics["constraint_violation"] = _safe_attr(m_final, "ConstrVio")
        metrics["bound_violation"] = _safe_attr(m_final, "BoundVio")
        metrics["integer_violation"] = _safe_attr(m_final, "IntVio")
        # A polished incumbent can be loaded into a full-bound publication
        # model before it computes a bound. Do not serialize Infinity to JSON.
        for key in ("objective_bound", "mip_gap"):
            value = metrics[key]
            if isinstance(value, (int, float)) and not math.isfinite(value):
                metrics[key] = None

    for key in ["results_summary", "summary", "integrated_summary", "metrics", "result_metrics"]:
        obj = exec_globals.get(key)
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k not in metrics:
                    metrics[k] = v

    alias_map = {
        "obj_val": "objective_value",
        "obj_bound": "objective_bound",
        "runtime": "integrated_runtime_sec",
    }
    for src, dst in alias_map.items():
        if src in metrics and dst not in metrics:
            metrics[dst] = metrics[src]

    return metrics


def _noop_display(*args, **kwargs) -> None:
    return None


def _identity_render(obj: object = "") -> object:
    return obj


class _CapturedStream:
    def __init__(self, log, console, silent: bool):
        self.log = log
        self.console = console
        self.silent = silent
        self.tail = ""
        self.truncated = False

    def write(self, text: str) -> int:
        self.log.write(text)
        if not self.silent:
            self.console.write(text)
        self.tail += text
        if len(self.tail) > 65536:
            self.tail = self.tail[-65536:]
            self.truncated = True
        return len(text)

    def flush(self) -> None:
        self.log.flush()
        if not self.silent:
            self.console.flush()

    @property
    def encoding(self):
        return self.log.encoding

    def isatty(self) -> bool:
        return False


def execute_cells(nb: dict, notebook_path: str, output_path: str, silent: bool) -> dict:
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    for cell in code_cells:
        cell["outputs"] = []
        cell["execution_count"] = None
        cell.get("metadata", {}).pop("runner", None)
    exec_globals = {
        "__name__": "__main__",
        "__file__": notebook_path,
        "display": _noop_display,
        "Markdown": _identity_render,
        "HTML": _identity_render,
    }
    real_stdout, real_stderr = sys.stdout, sys.stderr
    with open(output_path + ".log", "w", encoding="utf-8", buffering=1) as log:
        try:
            for idx, cell in enumerate(code_cells, 1):
                src = _source_to_text(cell.get("source", ""))
                code_text = "\n".join(
                    line for line in src.splitlines()
                    if not line.lstrip().startswith(("%", "!"))
                )
                if not code_text.strip():
                    continue
                print(f"__NB_CELL__ {idx}/{len(code_cells)}", file=real_stdout, flush=True)
                log.write(f"\n__NB_CELL__ {idx}/{len(code_cells)}\n")
                stdout = _CapturedStream(log, real_stdout, silent)
                stderr = _CapturedStream(log, real_stderr, silent)
                started = time.perf_counter()
                cell["execution_count"] = idx
                error = None
                try:
                    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                        exec(compile(code_text, notebook_path, "exec"), exec_globals, exec_globals)
                except Exception as exc:
                    error = {
                        "output_type": "error",
                        "ename": type(exc).__name__,
                        "evalue": str(exc),
                        "traceback": traceback.format_exc().splitlines(),
                    }
                    log.write("\n".join(error["traceback"]) + "\n")
                    raise
                finally:
                    for name, stream in (("stdout", stdout), ("stderr", stderr)):
                        stream.flush()
                        if stream.tail:
                            cell["outputs"].append(
                                {"output_type": "stream", "name": name, "text": stream.tail}
                            )
                    if error:
                        cell["outputs"].append(error)
                    cell.setdefault("metadata", {})["runner"] = {
                        "duration_s": time.perf_counter() - started,
                        "output_truncated": stdout.truncated or stderr.truncated,
                        "full_python_log": os.path.basename(output_path) + ".log",
                    }
        finally:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(nb, f, ensure_ascii=True, indent=1)
    return exec_globals


def main() -> int:
    notebook_path = sys.argv[1]
    updates_path = sys.argv[2]
    output_path = sys.argv[3]
    silent = sys.argv[4] == "1"
    metrics_path = sys.argv[5]

    updates = {}
    if updates_path and os.path.exists(updates_path):
        with open(updates_path, "r", encoding="utf-8") as f:
            updates = json.load(f)

    with open(notebook_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    if updates:
        patch_variable_assignments(nb, updates)

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    exec_globals = execute_cells(nb, notebook_path, output_path, silent)

    metrics = extract_metrics(exec_globals)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, default=str)

    return 0


if __name__ == "__main__":
    sys.exit(main())
