#!/bin/bash -l
# Submitted by submit_cluster_portfolio.sh; do not run workers on the login node.
#SBATCH --job-name=cluster-portfolio
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=cluster_portfolio_%A_%a.out
#SBATCH --error=cluster_portfolio_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load python/3.11.11-gcc-11.4.0-lkepskz
source .venv/bin/activate
export GRB_LICENSE_FILE="${GRB_LICENSE_FILE:-$HOME/gurobi.lic}"
# The six greedy full-plan passes run in parallel forked workers (no Gurobi there).
export CLUSTER_GFP_WORKERS="${CLUSTER_GFP_WORKERS:-6}"
echo "Job $SLURM_JOB_ID on $SLURM_JOB_NODELIST; CPUs=$SLURM_CPUS_PER_TASK; GFP workers=$CLUSTER_GFP_WORKERS"

case "${1:?Expected worker or aggregate}" in
    worker)
        test -r "$GRB_LICENSE_FILE" && test -s "$GRB_LICENSE_FILE" || {
            echo "Gurobi license is missing, empty, or unreadable on $(hostname): $GRB_LICENSE_FILE" >&2
            exit 1
        }
        # A shared-home lock covers overlapping updated submissions on any node.
        # Fail explicitly instead of wasting a compute allocation waiting for a license.
        umask 077
        exec 9>"$HOME/.lresp-gurobi.lock"
        if ! flock -n -x 9; then
            echo "Another licensed LResP job is active. Wait for it before resubmitting." >&2
            exit 1
        fi
        python cluster_portfolio.py worker "${2:?Expected manifest}" "${SLURM_ARRAY_TASK_ID:?}"
        ;;
    aggregate)
        python cluster_portfolio.py aggregate "${2:?Expected manifest}"
        ;;
    experiments-aggregate)
        python cluster_experiments.py aggregate "${2:?Expected manifest}"
        ;;
    *)
        echo "Expected worker, aggregate, or experiments-aggregate." >&2
        exit 1
        ;;
esac
