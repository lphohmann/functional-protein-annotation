#!/usr/bin/env bash
# Training on Tetralith (NSC) via Slurm + torchrun. Tetralith nodes have one T4 and
# 32 cores; on a site with several GPUs per node, raise --gpus-per-task.
#
#   sbatch scripts/slurm/train_ddp.sbatch configs/resnet.yaml name=resnet152_cluster
#
# Arguments are forwarded to kobench.train: config first, then key=value overrides.

#SBATCH --job-name=kobench
#SBATCH -n 1                        # one task; torchrun spawns one process per GPU
#SBATCH -c 32
#SBATCH --gpus-per-task=1
#SBATCH -t 24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=l.p.hohmann@gmail.com

set -euo pipefail
[ "$#" -gt 0 ] || { echo "usage: sbatch $0 <config.yaml> [key=value ...]" >&2; exit 2; }

MINIFORGE_MODULE="Miniforge/24.7.1-2-hpc1"
CONDA_ENV="kobench"                 # bare name = $HOME/.conda/envs/<name>; a /proj/... path also works

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

module load "$MINIFORGE_MODULE"
eval "$(conda shell.bash hook)"     # a batch shell has no `conda` function without this
conda activate "$CONDA_ENV"

NGPUS="$(nvidia-smi --list-gpus | wc -l)"
export OMP_NUM_THREADS=$(( 32 / NGPUS / 4 ))   # otherwise BLAS and the dataloader fight over 32 cores
echo "host=$(hostname) job=$SLURM_JOB_ID gpus=$NGPUS"

torchrun --standalone --nproc_per_node="$NGPUS" \
    -m kobench.train --config "$@" num_workers=8
