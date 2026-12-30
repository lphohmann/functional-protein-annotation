#!/usr/bin/env bash
# Multi-GPU training on a Slurm cluster with torchrun (single node).
#
#   sbatch scripts/slurm/train_ddp.sbatch configs/resnet.yaml name=resnet_4gpu
#
# STATUS: written but NOT yet tested on a cluster (the project was developed on
# Kaggle's 2xT4). Cluster-specific lines (module/conda names, partition,
# account) must be adapted to your site.
#
# Set --gres/--gpus-per-node and --cpus-per-task to match the GPU count you want
# to benchmark (1, 2, 4, ...); torchrun uses the same number of processes.
#SBATCH --job-name=kobench
#SBATCH --nodes=1
#SBATCH --ntasks=1                 # ONE task: torchrun itself spawns one process per GPU
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# #SBATCH --account=YOUR_ACCOUNT
# #SBATCH --partition=YOUR_GPU_PARTITION
set -euo pipefail
mkdir -p logs

# --- environment (adapt) ---
# module load Python/3.10 CUDA/12
# source .venv/bin/activate

# Number of GPUs Slurm gave us (falls back to 1 if the variable is not set).
NGPUS="${SLURM_GPUS_ON_NODE:-1}"

# --standalone: single-node rendezvous, no need to pick a free port by hand.
torchrun --standalone --nproc_per_node="$NGPUS" -m kobench.train --config "$@"
