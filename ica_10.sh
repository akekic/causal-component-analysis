#!/bin/bash
#SBATCH --array=3-9                          # Run 7 jobs for seeds 3,4,5,6,7,8,9
#SBATCH --job-name=ica_seed_%a               # %a gets replaced with array task ID
#SBATCH --output=ica_seed_%a_%j.log          # Separate log for each seed
#SBATCH --error=ica_seed_%a_%j.err           # Separate error log for each seed
#SBATCH --time=10:00:00                      # 8 hours per job
#SBATCH --gres=gpu:1                         # 1 GPU per job
#SBATCH --mem=32G                            # 32GB RAM
#SBATCH --cpus-per-task=4                    # 4 CPUs
#SBATCH --partition=dl_shared                     # GPU partition (change if needed)
#SBATCH --account=crispr_carb                # Your account

# Print job information
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "=========================================="

# Navigate to project directory
cd /qfs/projects/crispr_carb/Emily/causal-component-analysis


# script to run the rest of the training seeds for ICA for a full comparison

# Activate conda environment
source ~/.bashrc
conda activate venv

# Print environment info
echo "Python: $(which python)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "PyTorch Lightning version: $(python -c 'import pytorch_lightning; print(pytorch_lightning.__version__)')"
echo "GPU available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "Training seed: $SLURM_ARRAY_TASK_ID"
echo "=========================================="

# Run the ICA experiment with the array task ID as training seed
python -m experiments.cauca.main \
  --seed 0 \
  --training-seed $SLURM_ARRAY_TASK_ID \
  --model nonlinear \
  --batch-size 4096 \
  --lr 5e-4 \
  --max-epochs 100 \
  --k-flows 12 \
  --dgp graph-4-8 \
  --n-nonlinearities 3 \
  --lr-scheduler cosine \
  --lr-min 1e-7 \
  --accelerator gpu \
  --wandb \
  --wandb-project cca-experiments-1

# Print completion info
echo "=========================================="
echo "End time: $(date)"
echo "Job completed with exit code: $?"
echo "=========================================="
