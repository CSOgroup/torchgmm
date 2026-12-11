from __future__ import annotations

import logging
import os
import socket
import sys
import traceback
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import Dataset, TensorDataset

logger = logging.getLogger(__name__)

T = TypeVar("T")

_PRECISION_TO_DTYPE: dict[Any, torch.dtype] = {
    None: torch.float32,
    32: torch.float32,
    "32": torch.float32,
    "32-true": torch.float32,
    torch.float32: torch.float32,
    64: torch.float64,
    "64": torch.float64,
    "64-true": torch.float64,
    torch.float64: torch.float64,
}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _resolve_accelerator_and_devices(
    accelerator: str | torch.device | None,
    devices: int | list[int] | tuple[int, ...] | str | None,
) -> tuple[str, list[int | None]]:
    """Resolve user-friendly ``accelerator`` and ``devices`` into ``(device_type, device_ids)``."""
    explicit_device_id: int | None = None
    if isinstance(accelerator, torch.device):
        acc = accelerator.type
        explicit_device_id = accelerator.index
    elif accelerator is None or accelerator == "auto":
        if torch.cuda.is_available():
            acc = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            acc = "mps"
        else:
            acc = "cpu"
    elif isinstance(accelerator, str):
        acc_lower = accelerator.lower()
        if acc_lower.startswith("cuda:"):
            acc = "cuda"
            explicit_device_id = int(acc_lower.split(":", 1)[1])
        elif acc_lower in ("gpu", "cuda"):
            if not torch.cuda.is_available():
                raise ValueError(f"Requested accelerator={accelerator!r}, but CUDA is not available.")
            acc = "cuda"
        elif acc_lower == "mps":
            if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                raise ValueError("Requested accelerator='mps', but MPS is not available.")
            acc = "mps"
        elif acc_lower == "cpu":
            acc = "cpu"
        else:
            raise ValueError(
                f"Unsupported accelerator={accelerator!r}. Expected 'auto', 'cpu', 'gpu', 'cuda', 'cuda:<idx>', or 'mps'."
            )
    else:
        raise ValueError(f"Unsupported accelerator type: {type(accelerator).__name__}")

    if explicit_device_id is not None and devices in (None, "auto"):
        return acc, [explicit_device_id]

    if devices in (None, "auto"):
        return acc, [0] if acc == "cuda" else [None]

    if devices in (-1, "all"):
        if acc == "cuda":
            count = torch.cuda.device_count()
            return acc, list(range(max(count, 1)))
        return acc, [None]

    if isinstance(devices, int):
        if devices < 1:
            raise ValueError(f"`devices` must be >= 1 or -1, got {devices}.")
        if acc == "cuda":
            available = torch.cuda.device_count()
            if devices > available:
                raise ValueError(f"Requested {devices} CUDA devices, but only {available} available.")
            return acc, list(range(devices))
        if acc == "mps" and devices > 1:
            raise ValueError("MPS only supports a single device.")
        return acc, [None] * devices

    if isinstance(devices, (list, tuple)) and len(devices) > 0 and all(isinstance(d, int) for d in devices):
        if acc == "cuda":
            available = torch.cuda.device_count()
            for idx in devices:
                if idx < 0 or idx >= available:
                    raise ValueError(f"Invalid CUDA device index {idx}; available devices: 0..{available - 1}.")
            return acc, list(devices)
        if acc == "mps" and len(devices) > 1:
            raise ValueError("MPS only supports a single device.")
        return acc, [None] * len(devices)

    raise ValueError(f"Unsupported devices={devices!r}. Expected 'auto', 'all', -1, a positive int, or a list of ints.")


@dataclass(frozen=True)
class RuntimeConfig:
    """Resolved execution configuration for pure-PyTorch single-device or distributed training."""

    device_type: str
    device_ids: tuple[int | None, ...]
    dtype: torch.dtype
    max_epochs: int
    strategy: str
    enable_progress_bar: bool

    @property
    def world_size(self) -> int:
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
        return len(self.device_ids)

    def device_for_rank(self, rank: int = 0) -> torch.device:
        if self.device_type == "cuda":
            idx = self.device_ids[rank % len(self.device_ids)]
            return torch.device(f"cuda:{0 if idx is None else idx}")
        if self.device_type == "mps":
            return torch.device("mps")
        return torch.device("cpu")

    def single_device(self) -> RuntimeConfig:
        """Return a single-device config (used for inference after multi-process training)."""
        return RuntimeConfig(
            device_type=self.device_type,
            device_ids=(self.device_ids[0],),
            dtype=self.dtype,
            max_epochs=self.max_epochs,
            strategy="auto",
            enable_progress_bar=self.enable_progress_bar,
        )

    @classmethod
    def resolve(
        cls,
        *,
        default_max_epochs: int,
        max_epochs: int | None = None,
        accelerator: str | torch.device | None = None,
        devices: int | list[int] | tuple[int, ...] | str | None = None,
        precision: int | str | torch.dtype | None = None,
        strategy: str | None = None,
        enable_progress_bar: bool | None = None,
        trainer_params: dict[str, Any] | None = None,
    ) -> RuntimeConfig:
        """Build a :class:`RuntimeConfig` from direct kwargs and/or legacy ``trainer_params``."""
        tp = trainer_params or {}
        eff_acc = accelerator if accelerator is not None else tp.get("accelerator", "auto")
        eff_devices = devices if devices is not None else tp.get("devices", "auto")
        eff_precision = precision if precision is not None else tp.get("precision", 32)
        eff_max_epochs = max_epochs if max_epochs is not None else tp.get("max_epochs", default_max_epochs)
        eff_strategy = strategy if strategy is not None else tp.get("strategy", "auto")
        eff_prog_bar = (
            enable_progress_bar
            if enable_progress_bar is not None
            else tp.get("enable_progress_bar", logger.getEffectiveLevel() <= logging.INFO)
        )

        if eff_precision not in _PRECISION_TO_DTYPE:
            raise ValueError(
                f"Unsupported precision={eff_precision!r}. Expected 32, '32', '32-true', 64, '64', or '64-true'."
            )
        dtype = _PRECISION_TO_DTYPE[eff_precision]

        device_type, device_ids = _resolve_accelerator_and_devices(eff_acc, eff_devices)
        if device_type == "mps" and dtype == torch.float64:
            raise ValueError("MPS does not support float64 precision. Use precision=32 or accelerator='cpu'.")

        eff_strategy_str = "auto" if eff_strategy is None else str(eff_strategy).lower()
        if eff_strategy_str not in ("auto", "ddp", "ddp_spawn", "ddp_fork"):
            raise ValueError(
                f"Unsupported strategy={eff_strategy!r}. Expected 'auto', 'ddp', 'ddp_spawn', or 'ddp_fork'."
            )

        return cls(
            device_type=device_type,
            device_ids=tuple(device_ids),
            dtype=dtype,
            max_epochs=int(eff_max_epochs),
            strategy=eff_strategy_str,
            enable_progress_bar=bool(eff_prog_bar),
        )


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


def _check_dtype_precision(data: np.ndarray | torch.Tensor, dtype: torch.dtype) -> None:
    if data.dtype in (torch.float64, np.float64) and dtype == torch.float32:
        raise ValueError("Data is of type float64. Transform it to float32 or use precision=64.")


def _can_hold_on_device(n_bytes: int, device: torch.device) -> bool:
    if device.type == "cpu":
        return True
    if device.type == "cuda":
        try:
            free_mem, _ = torch.cuda.mem_get_info(device)
            return n_bytes <= free_mem * 0.25
        except RuntimeError:
            return False
    return n_bytes <= 2 * 1024**3


def _materialize_dataset(dataset: Dataset[Any]) -> torch.Tensor:
    if isinstance(dataset, TensorDataset) and len(dataset.tensors) == 1:
        return dataset.tensors[0]
    loader: TorchDataLoader[Any] = TorchDataLoader(dataset, batch_size=len(dataset), shuffle=False)  # type: ignore[arg-type]
    batch = next(iter(loader))
    if isinstance(batch, (tuple, list)):
        batch = batch[0]
    return torch.as_tensor(batch)


@dataclass
class PreparedData:
    """Data prepared once on a target device (or host if too large) for reuse across repeated fits."""

    tensor: torch.Tensor
    device: torch.device
    dtype: torch.dtype
    on_device: bool
    n_samples: int
    n_features: int
    x_norm2: torch.Tensor | None = None
    x2: torch.Tensor | None = None
    feature_var_mean: float | None = None
    x_mean: torch.Tensor | None = None
    xtx: torch.Tensor | None = None

    @classmethod
    def from_array(
        cls,
        data: np.ndarray | torch.Tensor | Dataset[Any] | PreparedData,
        device: torch.device,
        dtype: torch.dtype,
    ) -> PreparedData:
        """Prepare a dense array, tensor, or dataset on ``device`` with ``dtype`` (no-op if already prepared)."""
        if isinstance(data, PreparedData):
            if data.device == device and data.dtype == dtype:
                return data
            data = data.tensor

        if isinstance(data, Dataset):
            data = _materialize_dataset(data)

        _check_dtype_precision(data, dtype)
        if isinstance(data, torch.Tensor):
            t = data.detach()
            if t.dtype != dtype:
                t = t.to(dtype=dtype)
        else:
            arr = np.asarray(data)
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            t = torch.from_numpy(arr)
            if t.dtype != dtype:
                t = t.to(dtype=dtype)

        if t.ndim != 2:
            raise ValueError(
                f"Expected 2D tabular data of shape [num_datapoints, num_features], got shape {tuple(t.shape)}."
            )

        n_samples, n_features = int(t.shape[0]), int(t.shape[1])
        n_bytes = n_samples * n_features * t.element_size()

        if t.device == device:
            tensor = t.contiguous()
            on_device = True
        elif _can_hold_on_device(n_bytes, device):
            tensor = t.to(device=device, non_blocking=False).contiguous()
            on_device = True
        else:
            tensor = t.contiguous()
            on_device = False

        return cls(
            tensor=tensor,
            device=device,
            dtype=dtype,
            on_device=on_device,
            n_samples=n_samples,
            n_features=n_features,
        )

    def iter_chunks(self, chunk_size: int) -> Iterator[tuple[int, int, torch.Tensor]]:
        """Yield ``(start, end, chunk_on_device)`` slices."""
        n = self.n_samples
        if chunk_size >= n:
            x_c = self.tensor if self.on_device else self.tensor.to(self.device)
            yield 0, n, x_c
            return
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            x_c = self.tensor[start:end]
            if not self.on_device:
                x_c = x_c.to(self.device)
            yield start, end, x_c

    def ensure_x_norm2(self, chunk_size: int) -> torch.Tensor:
        """Return cached squared L2 norm per local row."""
        if self.x_norm2 is None:
            if self.on_device:
                if self.x2 is not None:
                    self.x_norm2 = self.x2.sum(dim=1)
                else:
                    self.x_norm2 = (self.tensor * self.tensor).sum(dim=1)
            else:
                norm2 = torch.empty(self.n_samples, device=self.device, dtype=self.dtype)
                for start, end, x_c in self.iter_chunks(chunk_size):
                    norm2[start:end] = (x_c * x_c).sum(dim=1)
                self.x_norm2 = norm2
        return self.x_norm2

    def ensure_x2(self) -> torch.Tensor | None:
        """Return cached elementwise squared tensor if resident and memory allows."""
        if self.x2 is not None:
            return self.x2
        if not self.on_device:
            return None
        n_bytes = self.n_samples * self.n_features * self.tensor.element_size()
        if _can_hold_on_device(n_bytes, self.device):
            self.x2 = self.tensor.square()
            return self.x2
        return None

    def ensure_feature_var_mean(self, chunk_size: int, collective: Collective | None = None) -> float:
        """Return cached global mean per-feature population variance."""
        if self.feature_var_mean is None:
            coll = collective or Collective.single()
            if not coll.is_distributed and self.on_device:
                self.feature_var_mean = float(self.tensor.var(dim=0, unbiased=False).mean().item())
            else:
                acc_dtype = torch.float64 if self.device.type != "mps" else self.dtype
                sum_x = torch.zeros(self.n_features, device=self.device, dtype=acc_dtype)
                sum_x2 = torch.zeros(self.n_features, device=self.device, dtype=acc_dtype)
                for _, _, x_c in self.iter_chunks(chunk_size):
                    sum_x.add_(x_c.sum(dim=0, dtype=acc_dtype))
                    sum_x2.add_(x_c.square().sum(dim=0, dtype=acc_dtype))
                n_total = torch.tensor(float(self.n_samples), device=self.device, dtype=acc_dtype)
                coll.all_reduce_sum(sum_x)
                coll.all_reduce_sum(sum_x2)
                coll.all_reduce_sum(n_total)
                mean = sum_x / n_total
                var = (sum_x2 / n_total - mean.square()).clamp_min_(0.0)
                self.feature_var_mean = float(var.mean().item())
        return self.feature_var_mean

    def ensure_x_mean(self, chunk_size: int, collective: Collective | None = None) -> torch.Tensor:
        """Return cached global feature mean vector on device."""
        if self.x_mean is None:
            coll = collective or Collective.single()
            if not coll.is_distributed and self.on_device:
                self.x_mean = self.tensor.mean(dim=0)
            else:
                acc_dtype = torch.float64 if self.device.type != "mps" else self.dtype
                s = torch.zeros(self.n_features, device=self.device, dtype=acc_dtype)
                for _, _, x_c in self.iter_chunks(chunk_size):
                    s.add_(x_c.sum(dim=0, dtype=acc_dtype))
                n_total = torch.tensor(float(self.n_samples), device=self.device, dtype=acc_dtype)
                coll.all_reduce_sum(s)
                coll.all_reduce_sum(n_total)
                self.x_mean = (s / n_total).to(self.dtype)
        return self.x_mean

    def ensure_xtx(self, chunk_size: int, collective: Collective | None = None) -> torch.Tensor:
        """Return cached global ``X^T @ X`` matrix on device."""
        if self.xtx is None:
            coll = collective or Collective.single()
            xtx = torch.zeros((self.n_features, self.n_features), device=self.device, dtype=self.dtype)
            for _, _, x_c in self.iter_chunks(chunk_size):
                xtx.addmm_(x_c.t(), x_c)
            coll.all_reduce_sum(xtx)
            self.xtx = xtx
        return self.xtx


class _ProgressBar:
    """Lightweight optional progress bar (uses ``tqdm`` when installed, no-op otherwise)."""

    def __init__(self, total: int, desc: str, enabled: bool):
        self._bar: Any = None
        if enabled and total > 0:
            try:
                from tqdm.auto import tqdm  # type: ignore[import-untyped]

                self._bar = tqdm(total=total, desc=desc, leave=False)
            except ImportError:
                self._bar = None

    def update(self, n: int = 1, **postfix: float) -> None:
        if self._bar is not None:
            if postfix:
                self._bar.set_postfix({k: f"{v:.4f}" for k, v in postfix.items()}, refresh=False)
            self._bar.update(n)

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()


def make_progress_bar(total: int, desc: str, enabled: bool, collective: Collective) -> _ProgressBar:
    """Create a progress bar on rank 0 when ``enabled`` is True."""
    return _ProgressBar(total=total, desc=desc, enabled=enabled and collective.rank == 0)


def _shard_tensor_for_rank(tensor: torch.Tensor, rank: int, world_size: int) -> torch.Tensor:
    n = int(tensor.shape[0])
    start = (rank * n) // world_size
    end = ((rank + 1) * n) // world_size
    return tensor[start:end]


def _distributed_worker(
    rank: int,
    world_size: int,
    port: int,
    config: RuntimeConfig,
    full_tensor: torch.Tensor,
    base_seed: int,
    fn: Callable[..., Any],
    kwargs: dict[str, Any],
    result_queue: Any,
) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        backend = "nccl" if config.device_type == "cuda" else "gloo"
        device = config.device_for_rank(rank)
        if config.device_type == "cuda":
            torch.cuda.set_device(device)
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        try:
            # Derive per-rank RNG seed deterministically from the parent's RNG state
            torch.manual_seed((base_seed + rank) % (2**63 - 1))
            local_tensor = _shard_tensor_for_rank(full_tensor, rank, world_size)
            prepared = PreparedData.from_array(local_tensor, device, config.dtype)
            collective = Collective(rank=rank, world_size=world_size)
            out = fn(prepared, collective=collective, **kwargs)
            if rank == 0:
                result_queue.put(("ok", out))
        finally:
            dist.destroy_process_group()
    except BaseException:  # noqa: BLE001
        result_queue.put(("err", traceback.format_exc()))


def run_with_runtime(
    config: RuntimeConfig,
    data: np.ndarray | torch.Tensor | Dataset[Any] | PreparedData,
    fn: Callable[..., T],
    **kwargs: Any,
) -> T:
    """Execute ``fn(prepared, collective=..., **kwargs)`` on 1 device, an active ``torch.distributed`` group, or spawned/forked DDP workers."""
    # Case 1: Caller already initialized torch.distributed (e.g. torchrun / SLURM)
    if dist.is_available() and dist.is_initialized():
        collective = Collective.from_dist()
        device = config.device_for_rank(collective.rank)
        if isinstance(data, PreparedData):
            prepared = PreparedData.from_array(data, device, config.dtype)
        else:
            base = _materialize_dataset(data) if isinstance(data, Dataset) else data
            _check_dtype_precision(base, config.dtype)
            tensor = (
                base if isinstance(base, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(np.asarray(base)))
            )
            local = _shard_tensor_for_rank(tensor, collective.rank, collective.world_size)
            prepared = PreparedData.from_array(local, device, config.dtype)
        return fn(prepared, collective=collective, **kwargs)

    # Case 2: Single-device fast path (zero multiprocessing overhead)
    if config.world_size == 1:
        device = config.device_for_rank(0)
        prepared = PreparedData.from_array(data, device, config.dtype)
        return fn(prepared, collective=Collective.single(), **kwargs)

    # Case 3: Multi-device launch via torch.multiprocessing + torch.distributed
    if isinstance(data, PreparedData):
        full_tensor = data.tensor.detach().cpu()
    elif isinstance(data, Dataset):
        full_tensor = _materialize_dataset(data).detach().cpu()
    elif isinstance(data, torch.Tensor):
        _check_dtype_precision(data, config.dtype)
        full_tensor = data.detach().cpu()
    else:
        _check_dtype_precision(data, config.dtype)
        full_tensor = torch.from_numpy(np.ascontiguousarray(np.asarray(data)))

    if full_tensor.dtype != config.dtype:
        full_tensor = full_tensor.to(dtype=config.dtype)
    if full_tensor.ndim != 2:
        raise ValueError(
            f"Expected 2D tabular data of shape [num_datapoints, num_features], got shape {tuple(full_tensor.shape)}."
        )

    use_fork = config.strategy == "ddp_fork" and sys.platform == "linux"
    start_method = "fork" if use_fork else "spawn"
    ctx = mp.get_context(start_method)
    if start_method == "spawn":
        full_tensor.share_memory_()

    port = _find_free_port()
    base_seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
    result_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_distributed_worker,
            args=(rank, config.world_size, port, config, full_tensor, base_seed, fn, kwargs, result_queue),
        )
        for rank in range(config.world_size)
    ]
    for p in procs:
        p.start()

    status: str | None = None
    payload: Any = None
    try:
        status, payload = result_queue.get()
    finally:
        for p in procs:
            p.join()

    if status == "err":
        raise RuntimeError(f"Distributed worker failed:\n{payload}")
    for p in procs:
        if p.exitcode != 0:
            raise RuntimeError(f"Distributed worker exited with non-zero exit code {p.exitcode}.")
    return payload
