#!/bin/bash

#SBATCH --job-name=question3
#SBATCH --output=question3.out
#SBATCH --gpus=1
#SBATCH --ntasks-per-gpu=1
#SBATCH --time=24:00:00
set -e

# virtual env in isambard
source ~/miniconda3/etc/profile.d/conda.sh
conda activate myenv

# isambard modules
module load cuda/12.6

# Pip installations
pip install "numpy<2" scipy scikit-learn seaborn lion-pytorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126 
pip install nvidia-cudnn-cu12
pip show torch

# ── Diagnostic info ──
echo "=== DIAGNOSTICS ==="
nvidia-smi
echo "---"
ulimit -a
echo "---"
free -h
echo "---"
df -h /dev/shm
echo "---"
python3 -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('cuDNN:', torch.backends.cudnn.version()); print('Device:', torch.cuda.get_device_name(0))"
echo "==================="
 
# ── Make CUDA errors synchronous so we get a real traceback ──
export CUDA_LAUNCH_BLOCKING=1

# Run scripts
python3 benchmark_runner.py q3 --data-path ./data_q3
python3 analysis.py q3 --output-dir ./analysis_q3