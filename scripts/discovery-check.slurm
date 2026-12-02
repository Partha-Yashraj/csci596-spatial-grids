#!/bin/bash
#SBATCH --job-name=rdf-gpu-check
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --time=00:05:00

set -euo pipefail

module load "${CUDA_MODULE:-cuda}"
nvcc --version
srun nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
