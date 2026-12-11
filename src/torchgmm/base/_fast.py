from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

_FAST_ACCELERATORS = {None, "auto", "cpu", "gpu", "cuda", "mps"}
_PRECISION_TO_DTYPE = {
    None: torch.float32,
    32: torch.float32,
    "32": torch.float32,
    "32-true": torch.float32,
    64: torch.float64,
    "64": torch.float64,
    "64-true": torch.float64,
}


def resolve_fast_device_and_dtype(
    data: Any,
    trainer_params: dict[str, Any],
) -> tuple[torch.device, torch.dtype] | None:
    """Return ``(device, dtype)`` when the direct single-device PyTorch backend applies, else ``None``."""
    if isinstance(data, PreparedData):
        return data.device, data.dtype
    if not isinstance(data, (np.ndarray, torch.Tensor)):
        return None
    if data.ndim != 2:
        return None

    accelerator = trainer_params.get("accelerator", "auto")
    if accelerator is not None and not isinstance(accelerator, str):
        return None
    if accelerator not in _FAST_ACCELERATORS:
        return None

    devices = trainer_params.get("devices", "auto")
    device_index: int | None = None
    if devices in (None, "auto", 1):
        device_index = None
    elif isinstance(devices, (list, tuple)) and len(devices) == 1 and isinstance(devices[0], int):
        device_index = devices[0]
    else:
        return None

    if trainer_params.get("num_nodes", 1) not in (None, 1):
        return None
    if trainer_params.get("strategy", "auto") not in (None, "auto"):
        return None
    if trainer_params.get("callbacks"):
        return None
    if trainer_params.get("logger") not in (None, False):
        return None
    if trainer_params.get("profiler") is not None:
        return None
    if trainer_params.get("plugins") is not None:
        return None

    precision = trainer_params.get("precision", 32)
    if precision not in _PRECISION_TO_DTYPE:
        return None
    dtype = _PRECISION_TO_DTYPE[precision]

    if accelerator == "cpu":
        device = torch.device("cpu")
    elif accelerator in ("gpu", "cuda"):
        if not torch.cuda.is_available():
            return None
        device = torch.device(f"cuda:{device_index}" if device_index is not None else "cuda")
    elif accelerator == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            return None
        device = torch.device("mps")
    else:  # "auto" or None
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{device_index}" if device_index is not None else "cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    # MPS does not support float64
    if device.type == "mps" and dtype == torch.float64:
        return None

    return device, dtype


def _check_dtype_precision(data: np.ndarray | torch.Tensor, dtype: torch.dtype) -> None:
    if data.dtype in (torch.float64, np.float64) and dtype == torch.float32:
        raise ValueError("Data is of type float64. Transform it to float32 or use trainer_params={'precision': 64}.")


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
        data: np.ndarray | torch.Tensor | PreparedData,
        device: torch.device,
        dtype: torch.dtype,
    ) -> PreparedData:
        """Prepare a dense array or tensor on ``device`` with ``dtype`` (no-op if already prepared)."""
        if isinstance(data, PreparedData):
            if data.device == device and data.dtype == dtype:
                return data
            data = data.tensor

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
        """Return cached squared L2 norm per row."""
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

    def ensure_feature_var_mean(self, chunk_size: int) -> float:
        """Return cached mean per-feature population variance."""
        if self.feature_var_mean is None:
            if self.on_device:
                self.feature_var_mean = float(self.tensor.var(dim=0, unbiased=False).mean().item())
            else:
                acc_dtype = torch.float64 if self.device.type != "mps" else self.dtype
                sum_x = torch.zeros(self.n_features, device=self.device, dtype=acc_dtype)
                sum_x2 = torch.zeros(self.n_features, device=self.device, dtype=acc_dtype)
                for _, _, x_c in self.iter_chunks(chunk_size):
                    sum_x.add_(x_c.sum(dim=0, dtype=acc_dtype))
                    sum_x2.add_(x_c.square().sum(dim=0, dtype=acc_dtype))
                mean = sum_x / self.n_samples
                var = (sum_x2 / self.n_samples - mean.square()).clamp_min_(0.0)
                self.feature_var_mean = float(var.mean().item())
        return self.feature_var_mean

    def ensure_x_mean(self, chunk_size: int) -> torch.Tensor:
        """Return cached feature mean vector on device."""
        if self.x_mean is None:
            if self.on_device:
                self.x_mean = self.tensor.mean(dim=0)
            else:
                acc_dtype = torch.float64 if self.device.type != "mps" else self.dtype
                s = torch.zeros(self.n_features, device=self.device, dtype=acc_dtype)
                for _, _, x_c in self.iter_chunks(chunk_size):
                    s.add_(x_c.sum(dim=0, dtype=acc_dtype))
                self.x_mean = (s / float(self.n_samples)).to(self.dtype)
        return self.x_mean

    def ensure_xtx(self, chunk_size: int) -> torch.Tensor:
        """Return cached ``X^T @ X`` matrix on device."""
        if self.xtx is None:
            xtx = torch.zeros((self.n_features, self.n_features), device=self.device, dtype=self.dtype)
            for _, _, x_c in self.iter_chunks(chunk_size):
                xtx.addmm_(x_c.t(), x_c)
            self.xtx = xtx
        return self.xtx
