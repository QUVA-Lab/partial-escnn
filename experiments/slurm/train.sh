#!/bin/bash
# Usage: sbatch [--job-name=NAME --time=HH:MM:SS] train.sh NAME SCRIPT [SCRIPT args...]
# e.g.   sbatch --job-name=qm9_learnO3_s0 train.sh qm9_learnO3_s0 point_tasks.py --task qm9 -g O3 --learn_eq -i 0
# Runs experiments/SCRIPT with -m disabled --save_stats $RUNS/NAME.pt; log in $RUNS/<job-name>-<jobid>.out.
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/work3/1/hpmlprjs/partial_escnn/runs/%x-%j.out

set -euo pipefail
NAME=$1; SCRIPT=$2; shift 2
RUNS=/gpfs/work3/1/hpmlprjs/partial_escnn/runs
source /home/larsve/projects/thesis_venv/bin/activate
# medmnist is not in the venv (medical_mnist2d.py); a copy lives next to the analysis
export PYTHONPATH=/gpfs/work3/1/hpmlprjs/partial_escnn/analysis/pylib${PYTHONPATH:+:$PYTHONPATH}
cd /gpfs/work3/1/hpmlprjs/partial_escnn/partial-escnn/experiments   # sys.path.append("..") finds the repo
python "$SCRIPT" -m disabled --nr_workers 12 --save_stats "$RUNS/$NAME.pt" "$@"
