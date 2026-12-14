from __future__ import annotations

import os
import pickle
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import Dataset

from .data.prepared import PreparedData, as_tensor
from .runtime import RuntimeConfig

T = TypeVar("T")


class Collective:
    """Minimal collective communication wrapper (no-op for single-device, ``torch.distributed`` for DDP)."""

    def __init__(self, rank: int = 0, world_size: int = 1):
        self.rank = rank
        self.world_size = world_size

    @classmethod
    def single(cls) -> Collective:
        return cls(rank=0, world_size=1)

    @classmethod
    def from_dist(cls) -> Collective:
        if dist.is_available() and dist.is_initialized():
            return cls(rank=dist.get_rank(), world_size=dist.get_world_size())
        return cls.single()

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    def all_reduce_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.world_size > 1:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tensor

    def all_gather_scalars(self, scalar: torch.Tensor) -> torch.Tensor:
        scalar_1d = scalar.reshape(1).contiguous()
        if self.world_size == 1:
            return scalar_1d
        gathered = [torch.empty_like(scalar_1d) for _ in range(self.world_size)]
        dist.all_gather(gathered, scalar_1d)
        return torch.cat(gathered, dim=0)

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        if self.world_size > 1:
            dist.broadcast(tensor, src=src)
        return tensor


def _shard_tensor_for_rank(tensor: torch.Tensor, rank: int, world_size: int) -> torch.Tensor:
    n = int(tensor.shape[0])
    start = (rank * n) // world_size
    end = ((rank + 1) * n) // world_size
    return tensor[start:end]


def _distributed_worker(
    rank: int,
    world_size: int,
    store_path: str,
    result_path: str,
    config: RuntimeConfig,
    full_tensor: torch.Tensor,
    base_seed: int,
    fn: Callable[..., Any],
    kwargs: dict[str, Any],
) -> None:
    backend = "nccl" if config.device_type == "cuda" else "gloo"
    device = config.device_for_rank(rank)
    if config.device_type == "cuda":
        torch.cuda.set_device(device)

    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(backend=backend, store=store, rank=rank, world_size=world_size)
    try:
        # Derive per-rank RNG seed deterministically from the parent's RNG state
        torch.manual_seed((base_seed + rank) % (2**63 - 1))
        local_tensor = _shard_tensor_for_rank(full_tensor, rank, world_size)
        prepared = PreparedData.from_array(local_tensor, device, config.dtype, copy=False)
        collective = Collective(rank=rank, world_size=world_size)
        out = fn(prepared, collective=collective, **kwargs)
        if rank == 0:
            # Serialize by value to a temp file (avoids PyTorch mp.Queue FD-passing race on worker exit)
            with Path(result_path).open("wb") as f:
                pickle.dump(out, f)
    finally:
        dist.destroy_process_group()


def run_with_runtime(
    config: RuntimeConfig,
    data: np.ndarray | torch.Tensor | Dataset[Any] | PreparedData,
    fn: Callable[..., T],
    **kwargs: Any,
) -> T:
    """Execute ``fn(prepared, collective=..., **kwargs)`` on 1 device, an active ``torch.distributed`` group, or local DDP workers."""
    # Case 1: Caller already initialized torch.distributed (e.g. torchrun / SLURM)
    if dist.is_available() and dist.is_initialized():
        collective = Collective.from_dist()
        device = config.device_for_external_rank()
        if isinstance(data, PreparedData):
            prepared = PreparedData.from_array(data, device, config.dtype, copy=False)
        else:
            tensor = as_tensor(data, config.dtype)
            local = _shard_tensor_for_rank(tensor, collective.rank, collective.world_size)
            prepared = PreparedData.from_array(local, device, config.dtype, copy=False)
        return fn(prepared, collective=collective, **kwargs)

    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        warnings.warn(
            "WORLD_SIZE > 1 but no distributed process group is initialized. Each process will fit "
            "independently. Call torch.distributed.init_process_group() before fitting with torchrun.",
            RuntimeWarning,
            stacklevel=3,
        )

    # Case 2: Single-device fast path (zero multiprocessing overhead)
    if config.world_size == 1:
        device = config.device_for_rank(0)
        prepared = PreparedData.from_array(data, device, config.dtype, copy=False)
        return fn(prepared, collective=Collective.single(), **kwargs)

    # Case 3: Local multi-device launch via torch.multiprocessing.start_processes + FileStore
    full_tensor = as_tensor(data, config.dtype).cpu()
    use_fork = config.strategy == "ddp_fork"
    start_method = "fork" if use_fork else "spawn"
    if start_method == "spawn":
        # Sharing storage in place would also replace the caller's storage (including NumPy views).
        full_tensor = full_tensor.clone().share_memory_()
        # The spawn pickler also shares tensor-valued options such as init_means.
        kwargs = {
            key: value.detach().clone() if isinstance(value, torch.Tensor) else value for key, value in kwargs.items()
        }

    base_seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
    with tempfile.TemporaryDirectory(prefix="torchgmm_ddp_") as tmp_dir:
        store_path = str(Path(tmp_dir) / "filestore")
        result_path = str(Path(tmp_dir) / "result.pkl")
        mp.start_processes(
            _distributed_worker,
            args=(config.world_size, store_path, result_path, config, full_tensor, base_seed, fn, kwargs),
            nprocs=config.world_size,
            join=True,
            start_method=start_method,
        )
        with Path(result_path).open("rb") as f:
            return pickle.load(f)
