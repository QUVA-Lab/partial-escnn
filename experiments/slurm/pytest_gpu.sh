#!/bin/bash
# Usage: sbatch experiments/slurm/pytest_gpu.sh [pytest args...]
# e.g.   sbatch experiments/slurm/pytest_gpu.sh -m cuda
# Runs the test suite (tests/) on one A100: the CUDA-only tests, and the device-generic ones on the GPU.
# Two workers: the 3D tied-model tests need ~30 GB of host memory each (120 GB per A100 job).
# Log in $RUNS/pytest-gpu-<jobid>.out.
#SBATCH --job-name=pytest-gpu
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/work3/1/hpmlprjs/partial_escnn/runs/%x-%j.out

set -euo pipefail
source /home/larsve/projects/thesis_venv/bin/activate
cd /gpfs/work3/1/hpmlprjs/partial_escnn/partial-escnn
nvidia-smi -L
python -m pytest tests -n 2 --durations=30 "$@"
