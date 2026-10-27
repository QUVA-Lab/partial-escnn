#!/bin/bash
# Usage: sbatch [--job-name=NAME --time=HH:MM:SS] train_many.sh LIST [PARALLEL]
# LIST: one run per line, "NAME SCRIPT [SCRIPT args...]" (# comments and blank lines skipped).
# Runs PARALLEL (default 4) of them at a time on the job's single GPU (the point networks use
# a fraction of an H100), each as train.sh would: experiments/SCRIPT -m disabled
# --save_stats $RUNS/NAME.pt --save_model $RUNS/models/NAME.pt, log $RUNS/NAME-<jobid>.out.
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/work3/1/hpmlprjs/partial_escnn/runs/%x-%j.out

set -euo pipefail
LIST=$(realpath "$1"); PARALLEL=${2:-4}
RUNS=/gpfs/work3/1/hpmlprjs/partial_escnn/runs
source /home/larsve/projects/thesis_venv/bin/activate
export PYTHONPATH=/gpfs/work3/1/hpmlprjs/partial_escnn/analysis/pylib${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / PARALLEL ))
cd ${REPO_DIR:-/gpfs/work3/1/hpmlprjs/partial_escnn/partial-escnn}/experiments
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-16} / PARALLEL - 1 ))
run() {
    local name=$1 script=$2; shift 2
    python "$script" -m disabled --nr_workers "$WORKERS" --save_stats "$RUNS/$name.pt" \
        --save_model "$RUNS/models/$name.pt" "$@" > "$RUNS/$name-${SLURM_JOB_ID:-local}.out" 2>&1 \
        && echo "done $name" || echo "FAILED $name"
}
while read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    while (( $(jobs -rp | wc -l) >= PARALLEL )); do wait -n || true; done
    # shellcheck disable=SC2086
    run $line &
done < "$LIST"
wait
