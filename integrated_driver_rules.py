"""Integrated_Baseline_Clean driver duty rules for the sequential pipeline.

The rule functions are not copied: they are extracted from
Integrated_Baseline_Clean.ipynb at load time and executed in a namespace built
the same way the notebook builds it (cells "Load matching input data" and
"Prepare resource metadata"). Both pipelines therefore apply identical shift
checks: boarding (home -> first task), leading and trailing crewed locomotive
deadheads, prior work, and the return to the driver's required end station all
count toward MAX_WORK_SECONDS; a duty without a known end station is rejected.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASELINE_NOTEBOOK = ROOT / "Integrated_Baseline_Clean.ipynb"
RULE_FUNCTIONS = (
    "_drv_col_span_ok", "_drv_home_stn", "_drv_end_stn", "_drv_sp_km",
    "_stn_sp_km", "_dh_export_km", "_loco_home_station", "_in_night_window",
)
MAX_WORK_SECONDS = 12 * 3600
MAX_DRIVE_DAY = 9 * 3600
MAX_DRIVE_NIGHT = 8 * 3600
NIGHT_WEIGHT = MAX_DRIVE_DAY / MAX_DRIVE_NIGHT
CET_OFFSET = 3600
DRV_SPEED_KMH = 100.0
LOCO_SPEED_KMH = 57.0


def baseline_rule_sources(notebook: Path = BASELINE_NOTEBOOK) -> dict:
    """Return the notebook's source for each rule function."""
    data = json.loads(Path(notebook).read_text(encoding="utf-8"))
    found = {}
    for cell in data["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in RULE_FUNCTIONS:
                found.setdefault(node.name, ast.get_source_segment(source, node))
    missing = sorted(set(RULE_FUNCTIONS) - set(found))
    if missing:
        raise ValueError(f"{notebook} lacks driver rule functions: {missing}")
    return found


def load_full_shortest_paths(path) -> dict:
    """Full-network shortest paths in km, converted as the Baseline notebook does."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return {
        src: {
            dst: {"weight": info["weight"] / 1000.0}
            for dst, info in dsts.items() if isinstance(info, dict) and "weight" in info
        }
        for src, dsts in raw.items()
    }


def build_rules(data_locomotive: dict, data_drivers: dict, full_sp_data: dict,
                notebook: Path = BASELINE_NOTEBOOK) -> dict:
    """Namespace with Baseline's rule functions bound to this instance's data."""
    driver_graph = data_drivers.get("driver_graph") or {}
    trip_lookup = data_drivers["trip_lookup"]
    ni = driver_graph.get("node_info", {})
    drv_nodes_all = {str(n) for n in driver_graph.get("nodes", ())}

    origin_lookup = {origin[0]: origin[1] for origin in data_locomotive.get("valid_origins", [])}
    loco_adj = data_locomotive["duty_graph"]["adjacency_list"]
    origin_ids = {str(entry[0]) for entry in data_locomotive.get("valid_origins", [])}
    loco_start_for_L = {}
    for l in data_locomotive["paths"]:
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

    curr_station = {}
    for key, info in trip_lookup.items():
        curr_station[key] = info["origin"]
        curr_station[key if isinstance(key, str) else str(key)] = info["origin"]

    driver_start_node, driver_end_node = {}, {}
    for n in drv_nodes_all:
        if n.startswith("driver_") and not n.endswith("_end") and n + "_end" in drv_nodes_all:
            driver_start_node[n] = n
            driver_end_node[n] = n + "_end"
    drv_trip_nodes = {n for n in drv_nodes_all if n in trip_lookup or n.isdigit()}
    drv_interior = drv_trip_nodes | {n for n in drv_nodes_all if n.startswith("dh_")}

    node_dep, node_arr = {}, {}
    for n in drv_interior:
        info = ni.get(n, {})
        dep, arr = info.get("departure_time"), info.get("arrival_time")
        if dep is None or arr is None or not math.isfinite(dep) or not math.isfinite(arr) or arr - dep < 0:
            continue
        node_dep[n], node_arr[n] = dep, arr
    loco_trip_nodes = {str(n) for n in data_locomotive["duty_graph"]["nodes"] if not str(n).startswith("start_")}
    for n in loco_trip_nodes:
        if n not in node_dep:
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

    node_orig, node_dest = {}, {}
    for n in drv_trip_nodes:
        info, ti = ni.get(n, {}), None
        if "origin" not in info or "destination" not in info:
            try:
                ti = trip_lookup.get(n) or trip_lookup.get(int(n))
            except (TypeError, ValueError):
                ti = None
        if "origin" in info:
            node_orig[n] = str(info["origin"])
        elif ti and "origin" in ti:
            node_orig[n] = str(ti["origin"])
        if "destination" in info:
            node_dest[n] = str(info["destination"])
        elif ti and "destination" in ti:
            node_dest[n] = str(ti["destination"])
    for n in drv_nodes_all:
        info, stn = ni.get(n, {}), None
        if n in node_orig or n in node_dest:
            stn = node_dest.get(n) or node_orig.get(n)
        elif "destination" in info:
            stn = str(info["destination"])
        elif "origin" in info:
            stn = str(info["origin"])
        elif "station" in info:
            stn = str(info["station"])
        if stn is not None:
            node_dest.setdefault(n, stn)
            node_orig.setdefault(n, stn)

    namespace = {
        "math": math, "driver_graph": driver_graph, "driver_lookup": data_drivers.get("driver_lookup", {}),
        "trip_lookup": trip_lookup, "origin_lookup": origin_lookup, "loco_start_for_L": loco_start_for_L,
        "curr_station": curr_station, "driver_start_node": driver_start_node,
        "driver_end_node": driver_end_node, "node_dep": node_dep, "node_arr": node_arr,
        "_node_orig_stn": node_orig, "_node_dest_stn": node_dest,
        "_dh_sp_data": data_locomotive.get("optimized_disrupted_shortest_path_data", {}),
        "_disruption_end": data_locomotive.get("disruption_end"), "_full_sp_data": full_sp_data,
        "MAX_WORK_SECONDS": MAX_WORK_SECONDS, "MAX_DRIVE_DAY": MAX_DRIVE_DAY,
        "NIGHT_WEIGHT": NIGHT_WEIGHT, "CET_OFFSET": CET_OFFSET,
        "_DRV_SPEED_KMH": DRV_SPEED_KMH, "_LOCO_SPEED_KMH": LOCO_SPEED_KMH,
    }
    sources = baseline_rule_sources(notebook)
    for name in RULE_FUNCTIONS:
        exec(compile(sources[name], f"<{Path(notebook).name}:{name}>", "exec"), namespace)
    return namespace


def night_weight(rules: dict, dep: float, arr: float) -> float:
    """Baseline's night weighting for a leg touching the 22:00-06:00 window."""
    in_night = rules["_in_night_window"]
    dep_tod = (dep + CET_OFFSET) % 86400
    arr_tod = (arr + CET_OFFSET) % 86400
    return NIGHT_WEIGHT if in_night(dep_tod) or in_night(arr_tod) else 1.0
