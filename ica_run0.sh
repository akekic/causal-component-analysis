#!/bin/bash
#SBATCH --job-name=ica_experiment
#SBATCH --output=ica_experiment_%j.log
#SBATCH --error=ica_experiment_%j.err
#SBATCH --time=08:00:00           # 8 hours (for 1 run with buffer)
#SBATCH --gres=gpu:1              # Request 1 GPU
#SBATCH --mem=32G                 # Memory
#SBATCH --cpus-per-task=4         # CPUs
#SBATCH --partition=a100       # GPU partition (change if your cluster uses different name)

# Print job information
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "=========================================="

# Navigate to project directory
cd /qfs/projects/crispr_carb/Emily/causal-component-analysis

# Activate conda environment
source ~/.bashrc
conda activate venv

# Print environment info
echo "Python: $(which python)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "PyTorch Lightning version: $(python -c 'import pytorch_lightning; print(pytorch_lightning.__version__)')"
echo "GPU available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "=========================================="

# Run the experiment
python ICA_single_experiment.py

# Print completion info
echo "=========================================="
echo "End time: $(date)"
echo "Job completed with exit code: $?"
