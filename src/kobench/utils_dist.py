"""Small helpers for (optional) distributed training with torchrun.

The same training script runs in three modes without code changes:
  * plain ``python train.py``           -> 1 process (CPU or 1 GPU)
  * ``torchrun --nproc_per_node=2 ...`` -> 2 processes, one per GPU (DDP)
  * ``srun``/``sbatch`` + torchrun       -> multi-GPU on a cluster

torchrun sets the environment variables RANK, WORLD_SIZE and LOCAL_RANK; if they
are missing we simply run as a single process.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist


@dataclass
class DistContext:
    rank: int  # global process id (0 .. world_size-1)
    world_size: int  # total number of processes
    local_rank: int  # process id on this node = which GPU to use
    device: torch.device
    distributed: bool

    @property
    def is_main(self) -> bool:
        """Only rank 0 logs, writes checkpoints and results (otherwise every
        process would write the same file at the same time)."""
        return self.rank == 0


def setup_distributed() -> DistContext:
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    distributed = world_size > 1

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)  # must happen before creating the process group
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    if distributed:
        # NCCL is the fast GPU backend; gloo is the CPU fallback (used in tests).
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend)
    return DistContext(rank, world_size, local_rank, device, distributed)


def cleanup_distributed(ctx: DistContext) -> None:
    if ctx.distributed:
        dist.destroy_process_group()


def barrier(ctx: DistContext) -> None:
    """Wait until every process reaches this point (e.g. rank 0 finished writing a file)."""
    if ctx.distributed:
        dist.barrier()


def all_reduce_sum(tensor: torch.Tensor, ctx: DistContext) -> torch.Tensor:
    """Sum a tensor over all processes (in place) and return it."""
    if ctx.distributed:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
