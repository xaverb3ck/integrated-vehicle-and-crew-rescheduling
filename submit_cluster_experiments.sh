#!/bin/bash -l
# Submit all docu experiments (see cluster_experiments.py --help). On the cluster,
# from the project root:
#   bash submit_cluster_experiments.sh                           # all studies, all instances
#   bash submit_cluster_experiments.sh --studies runtime         # runtime study only
#   bash submit_cluster_experiments.sh --studies graph-size,maintenance
#   bash submit_cluster_experiments.sh --instances S01 --studies runtime   # quick pilot
#   bash submit_cluster_experiments.sh --retry results/cluster_experiments/<run-id>/summary.json
#                                                                # rerun only that batch's failures
# Studies: runtime (integrated + sequential, rho 0.25/0.5/1/1.5/2.5), graph-size (75/50),
# buy-time (0.5 h bridge, 30-minute budget), maintenance (integrated + sequential),
# open-ended (Integrated_Open_Duty without/with maintenance, each also with 9 h / 8 h driving).
# rho = 1 is 300 s per instance including preprocessing; late runs are still reported.
# Tasks run one at a time: one job array per time limit, chained with dependencies,
# five-minute runs first. A final job writes
# results/cluster_experiments/<run-id>/experiments_results.xlsx.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
module purge
module load python/3.11.11-gcc-11.4.0-lkepskz
source .venv/bin/activate
export GRB_LICENSE_FILE="${GRB_LICENSE_FILE:-$HOME/gurobi.lic}"
GRB_LICENSE_FILE=$(readlink -f "$GRB_LICENSE_FILE")
export GRB_LICENSE_FILE
test -s "$GRB_LICENSE_FILE" || { echo "Missing/empty Gurobi license file." >&2; exit 1; }
python -c 'import numpy, pandas, openpyxl, psutil, gurobipy'
command -v flock >/dev/null
command -v timeout >/dev/null
umask 077
# Serialize submission itself, so simultaneous invocations cannot bypass dependencies.
exec 8>"$HOME/.lresp-portfolio-submit.lock"
flock -x 8
previous=$(squeue --noheader --user="$USER" --format='%F %j' |
    awk '$2 == "cluster-portfolio" || $2 == "integrated-all" {print $1}' |
    sort -u | paste -sd: -)
if [[ -n "$previous" ]]; then
    echo "Waiting for existing jobs before starting the experiments: $previous"
fi

manifest=$(python cluster_experiments.py prepare "$@")
count=$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["tasks"]))' "$manifest")
echo "Manifest: $manifest ($count runs)"
while read -r time_limit indices; do
    dependency=()
    [[ -n "$previous" ]] && dependency=(--dependency="afterany:$previous")
    job=$(sbatch --parsable --export=ALL --time="$time_limit" "${dependency[@]}" \
        --array="${indices}%1" run_cluster_portfolio.slurm worker "$manifest")
    job=${job%%;*}
    echo "Submitted array $job: tasks $indices, time limit $time_limit each."
    previous=$job
done < <(python cluster_experiments.py groups "$manifest")
if ! aggregate_job=$(sbatch --parsable --export=ALL --dependency="afterany:$previous" --cpus-per-task=1 --mem=8G \
    run_cluster_portfolio.slurm experiments-aggregate "$manifest"); then
    echo "Aggregation submission failed. The worker arrays are still submitted." >&2
    echo "After they finish, run: python cluster_experiments.py aggregate '$manifest'" >&2
    exit 1
fi
echo "Aggregation job: $aggregate_job (failed runs are listed, not hidden)."
