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
