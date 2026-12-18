"""Small, explicit distributed helpers (NCCL on GPU, Gloo on CPU)."""

from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist


def env_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def env_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def env_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def init_distributed(backend: str | None = None, timeout_minutes: int = 30):
    world = env_world_size()
    if world <= 1:
        return False, 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not dist.is_initialized():
        if backend is None:
            backend = "nccl" if torch.cuda.is_available() else "gloo"
        if backend == "nccl":
            torch.cuda.set_device(env_local_rank())
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=timeout_minutes))
    backend = dist.get_backend()
    rank = dist.get_rank()
    if backend == "nccl":
        torch.cuda.set_device(env_local_rank())
        device = torch.device("cuda", env_local_rank())
    else:
        device = torch.device("cpu")
    return True, rank, dist.get_world_size(), device


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def all_reduce_min_int(value: int) -> int:
    if not dist.is_initialized():
        return value
    tensor = torch.tensor([value], dtype=torch.int32)
    dist.all_reduce(tensor, op=dist.ReduceOp.MIN)
    return int(tensor.item())


def broadcast_object(value, src: int = 0):
    if not dist.is_initialized():
        return value
    holder = [value]
    dist.broadcast_object_list(holder, src=src)
    return holder[0]


def all_gather_object(value):
    if not dist.is_initialized():
        return [value]
    holder = [None] * dist.get_world_size()
    dist.all_gather_object(holder, value)
    return holder


def is_rank0() -> bool:
    return env_rank() == 0


def cleanup() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()
