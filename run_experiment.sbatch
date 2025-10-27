#!/usr/bin/env bash
# Minimal Slurm launcher for Causal Component Analysis (CCA)
# Usage: update sbatch script below and run using `sbatch run_cauca_experiments.sbatch`
#SBATCH --job-name=cca
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8            
##SBATCH --mem=32G                   
#SBATCH --time=08:00:00              
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --partition=a100   # pick multi GPU cluster
#SBATCH --gres=gpu:4
set -euo pipefail
echo "[CCA] Job: $SLURM_JOB_ID | Host: $(hostname) | PWD: $(pwd)"
# Load modules and activate environment (REQUIRED: edit these)
module purge
# module load cuda/11.7
# module load python
source .venv/bin/activate
# sanity check of the environment and cuda for troubleshooting
module list || true
which python; python -V
python - <<'PY'
import sys, os
print("[env] sys.executable:", sys.executable)
try:
    import torch
    print("[env] torch:", torch.__version__, "torch.cuda:", getattr(torch.version, "cuda", None), "available:", torch.cuda.is_available())
    import os.path as p
    print("[env] torch path:", p.dirname(torch.__file__))
except Exception as e:
    print("[env] torch import error:", e)
PY
command -v nvidia-smi && nvidia-smi || echo "[env] nvidia-smi not found"
echo "[env] CUDA_HOME=${CUDA_HOME:-unset}"
echo "[env] LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-unset}"

# Run your Python orchestrator script
CMD=(python3 CCA_1.py)

echo "[CCA] Launching: ${CMD[*]}"
srun "${CMD[@]}"
