#!/usr/bin/env bash
# Run 9 CauCA experiments varying nonlinearities (2, 3, 5)
# Each with 3 training seeds
# Usage: sbatch run_all_cauca_experiments.sbatch

#SBATCH --job-name=cauca_9exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --partition=a100
#SBATCH --account=crispr_carb
#SBATCH --gres=gpu:4

set -euo pipefail

echo "[CauCA] Job: $SLURM_JOB_ID | Host: $(hostname) | PWD: $(pwd)"
echo "[CauCA] Started: $(date)"

# Load modules and activate environment
module purge
source .venv/bin/activate

# Sanity check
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

# Fixed training parameters
SEED=0
MODEL=nonlinear
BATCH_SIZE=4096
LR=5e-4
MAX_EPOCHS=100
K_FLOWS=12
DGP_NAME=graph-4-random-1
LR_SCHED=cosine
LR_MIN=1e-7
ACCELERATOR=gpu
DEVICES=4
NUM_NODES=1
STRATEGY=ddp

# NCCL hints for multi-GPU
export NCCL_DEBUG=WARN
export NCCL_ASYNC_ERROR_HANDLING=1

# Arrays for experiments
NONLINEARITIES=(2 3 5)
TRAINING_SEEDS=(0 1 2)

# Create output directory
mkdir -p experiments/cauca/results/CCA_output_3_nonlin

# Track overall progress
TOTAL_RUNS=9
RUN_NUM=0
START_TIME=$(date +%s)

echo ""
echo "================================================================================"
echo "Running 9 CauCA Experiments: 3 nonlinearities × 3 training seeds"
echo "================================================================================"
echo ""

# Loop through all combinations
for N_NONLIN in "${NONLINEARITIES[@]}"; do
  echo ""
  echo "################################################################################"
  echo "Starting experiments with ${N_NONLIN} nonlinearities"
  echo "################################################################################"
  echo ""
  
  for TSEED in "${TRAINING_SEEDS[@]}"; do
    RUN_NUM=$((RUN_NUM + 1))
    
    echo ""
    echo "================================================================================"
    echo "RUN ${RUN_NUM}/${TOTAL_RUNS}: ${N_NONLIN} nonlinearities, training_seed=${TSEED}"
    echo "Started: $(date)"
    echo "================================================================================"
    echo ""
    
    RUN_START=$(date +%s)
    
    # Build command
    CMD=( python -m experiments.cauca.main \
      --seed "$SEED" \
      --training-seed "$TSEED" \
      --model "$MODEL" \
      --batch-size "$BATCH_SIZE" \
      --lr "$LR" \
      --max-epochs "$MAX_EPOCHS" \
      --k-flows "$K_FLOWS" \
      --dgp "$DGP_NAME" \
      --n-nonlinearities "$N_NONLIN" \
      --lr-scheduler "$LR_SCHED" \
      --lr-min "$LR_MIN" \
      --accelerator "$ACCELERATOR" \
      --devices "$DEVICES" \
      --num-nodes "$NUM_NODES" \
      --strategy "$STRATEGY" \
      --wandb \
      --wandb-project "cca-experiments-1" \
    )
    
    echo "[CauCA] Command: ${CMD[*]}"
    echo ""
    
    # Run experiment
    if srun "${CMD[@]}"; then
      RUN_END=$(date +%s)
      DURATION=$((RUN_END - RUN_START))
      echo ""
      echo "================================================================================"
      echo "✓ RUN ${RUN_NUM}/${TOTAL_RUNS} COMPLETED"
      echo "Duration: $(date -ud "@$DURATION" +'%H:%M:%S')"
      echo "Finished: $(date)"
      echo "================================================================================"
      echo ""
    else
      RUN_END=$(date +%s)
      DURATION=$((RUN_END - RUN_START))
      echo ""
      echo "================================================================================"
      echo "✗ RUN ${RUN_NUM}/${TOTAL_RUNS} FAILED"
      echo "Duration: $(date -ud "@$DURATION" +'%H:%M:%S')"
      echo "================================================================================"
      echo ""
    fi
    
  done
done

# Final summary
END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))

echo ""
echo "================================================================================"
echo "ALL EXPERIMENTS COMPLETED"
echo "================================================================================"
echo "Total runs: ${TOTAL_RUNS}"
echo "Total duration: $(date -ud "@$TOTAL_DURATION" +'%H:%M:%S')"
echo "Started:  $(date -d @$START_TIME)"
echo "Finished: $(date -d @$END_TIME)"
echo "================================================================================"
echo ""
