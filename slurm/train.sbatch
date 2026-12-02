#!/usr/bin/env bash
#SBATCH --job-name=dynaflow-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=14:00:00
#SBATCH --signal=USR1@120
#SBATCH --output=outputs/slurm/%x-%j.out
set -euo pipefail
DYNAFLOW_ROOT=${DYNAFLOW_ROOT:-$SLURM_SUBMIT_DIR}
DYNAFLOW_PYTHON=${DYNAFLOW_PYTHON:-$DYNAFLOW_ROOT/.venv/bin/python}
cd "$DYNAFLOW_ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
unset SLURM_TRES_PER_TASK
srun "$DYNAFLOW_PYTHON" -m dynaflowslam --threads "$OMP_NUM_THREADS" train "$@" --device cuda
