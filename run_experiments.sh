#!/bin/bash
#SBATCH --job-name=cauca_experiments
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=experiments_%j.log
#SBATCH --error=experiments_%j.err

echo "Job started: $(date)"

# Initialize conda
eval "$(conda shell.bash hook)"

# Load CUDA
module load cuda/12.9.1
export LD_LIBRARY_PATH=/share/apps/cuda/12.9.1/lib64:$LD_LIBRARY_PATH
export CUDA_HOME=/share/apps/cuda/12.9.1

# Activate conda environment
conda activate cca_env

# Verify setup
echo "Python: $(which python)"
echo "Conda env: $CONDA_DEFAULT_ENV"
nvidia-smi
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

# Run experiments
cd /qfs/people/dogb300/causal-component-analysis
python CCA_1.py

echo "Job completed: $(date)"