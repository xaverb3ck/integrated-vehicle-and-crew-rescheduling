# Integrated Vehicle and Crew Rescheduling

This repository contains the code and input files for the railway vehicle and
crew rescheduling experiments, together with the merged final experiment
results.

## Final experiment

The merged result covers 20 disruption instances and 22 configurations across
the runtime, graph-size, buy-time, maintenance, and open-ended-duty studies.
It contains 440 successful runs. Failed runs from the initial batches were
replaced by successful retries before aggregation.

The consolidated workbook and summary are in
[`results/final-experiment/`](results/final-experiment/). Individual batch
logs, intermediate outputs, and historical result folders are intentionally
not included.

## Repository contents

- The notebooks and Python/SLURM scripts used to run the integrated and
  sequential experiments.
- The network, disruption, driver-status, mapping, and original crew-plan
  inputs for instances S01-S20.
- The consolidated final results only.

Notebook outputs were cleared from the source notebooks to avoid bundling
intermediate or stale execution output.

## Reproducing the experiments

The experiment runner is designed for a Linux SLURM cluster. The original runs
used Python 3.11 and Gurobi 13.0.3. A working Gurobi installation and license
are required; no license file is included in this repository.

Create and activate a virtual environment on the cluster, then install the
Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas openpyxl psutil gurobipy
```

Set `GRB_LICENSE_FILE` to a valid license file outside the repository, then
submit all studies and instances:

```bash
bash submit_cluster_experiments.sh
```

The default command runs the complete experiment design. Options for selecting
studies or instances are documented in `cluster_experiments.py`.

## Running experiments locally

The SLURM launcher and its worker scripts cannot be used on a personal
computer. To run the notebook pipeline on a local machine, install Python 3.11,
JupyterLab, the Python dependencies, and Gurobi with a working license:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab numpy pandas openpyxl psutil gurobipy
```

On Windows PowerShell, activate the environment with
`.venv\Scripts\Activate.ps1` instead of the `source` command. Set
`GRB_LICENSE_FILE` to the path of your valid Gurobi license file before
starting Jupyter (for example, `$env:GRB_LICENSE_FILE = "C:\path\to\gurobi.lic"`
in PowerShell or `export GRB_LICENSE_FILE="$HOME/gurobi.lic"` in a
Linux/macOS shell); the license is not included in this repository.

Choose the solver and driver-path notebooks by setting these environment
variables, then open `Integrated_all.ipynb` from the repository root. For
example, in PowerShell:

```powershell
$env:CLUSTER_INTEGRATED_NOTEBOOK = "Integrated_Baseline_Clean.ipynb"
$env:CLUSTER_DRIVERS_NOTEBOOK = "drivers_return_required.ipynb"
jupyter lab Integrated_all.ipynb
```

In the first configuration cell of `Integrated_all.ipynb`, set
`INSTANCES_TO_RUN = ["S01"]` for a pilot (replace `S01` with an available
instance ID), then run the notebook from top to bottom. Use `None` to run the
notebook's full configured instance list. The orchestrator runs locomotive
rescheduling, driver-path generation, and the selected solver notebook for each
instance. Select other solver/driver notebooks by changing the two environment
variables:

| Study | `CLUSTER_INTEGRATED_NOTEBOOK` | `CLUSTER_DRIVERS_NOTEBOOK` |
| --- | --- | --- |
| Baseline integrated | `Integrated_Baseline_Clean.ipynb` | `drivers_return_required.ipynb` |
| Buy-time | `Integrated_Buy_Time _Clean.ipynb` | `drivers_return_required.ipynb` |
| Maintenance | `Integrated_Loco_Maintenance.ipynb` | `drivers_return_required.ipynb` |
| Open-ended duty | `Integrated_Open_Duty.ipynb` | `drivers_open_duty.ipynb` |
| Sequential | `sequential_ColCost_LPcontig.ipynb` | `drivers_return_required.ipynb` |

Change the selected notebook's experiment parameters in that notebook before
running if you want settings other than its defaults. The notebook writes
intermediate data under `batch_runs/`, `graphs_and_paths/`, and `results/`.
These runs are sequential and use your local machine's memory and CPU; start
with one instance, especially on machines with limited RAM. Local notebook runs
do not use the SLURM runner's isolation or scheduling, or produce its
cross-study summary workbook.
