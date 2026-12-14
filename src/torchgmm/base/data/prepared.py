from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import Dataset, TensorDataset

if TYPE_CHECKING:
    from torchgmm.base.distributed import Collective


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


def as_tensor(
    data: np.ndarray | torch.Tensor | Dataset[Any] | PreparedData,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Validate the shared single-device and distributed tensor input contract."""
    if isinstance(data, PreparedData):
        data = data.tensor
    elif isinstance(data, Dataset):
        data = _materialize_dataset(data)
    if data.dtype in (torch.float64, np.float64) and dtype == torch.float32:
        raise ValueError("Data is of type float64. Transform it to float32 or use precision=64.")
    t = data.detach() if isinstance(data, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(data))
    if t.ndim != 2:
        raise ValueError(
            f"Expected 2D tabular data of shape [num_datapoints, num_features], got shape {tuple(t.shape)}."
        )
    return t.to(dtype=dtype)


_HOST_STREAM_TARGET_BYTES = 64 * 1024 * 1024


@dataclass
class PreparedData:
    """
    Data prepared once on a target device (or host if too large) for reuse across repeated fits.

    For single-device multi-fit workflows (e.g. sweeping over the number of clusters ``K`` or
    multiple random restarts), prepare the input once with :meth:`from_array` and pass the
    resulting :class:`PreparedData` object to :meth:`~torchgmm.bayes.GaussianMixture.fit`,
    :meth:`~torchgmm.bayes.GaussianMixture.fit_predict`, or
    :meth:`~torchgmm.clustering.KMeans.fit` to avoid repeated host-to-device transfers and
    recomputing derived statistics.

    Notes
    -----
    - By default, ``from_array`` takes a snapshot of raw input, so later in-place changes to
      the source array do not affect the prepared data or its cached statistics. For data
      kept on the host (or already on the target device) this holds a second copy in memory;
      pass ``copy=False`` to avoid it when the source will not be modified.
    - Treat the prepared tensor itself as read-only: cached statistics are not invalidated if
      it is modified in place.
    - When running inside an externally initialized ``torch.distributed`` process group (e.g.
      ``torchrun``), a ``PreparedData`` instance is treated as the caller's already-local shard
      on that rank.
    """

    tensor: torch.Tensor
    device: torch.device
    dtype: torch.dtype
    on_device: bool
    n_samples: int
    n_features: int
    feature_var_mean: float | None = None
    x_mean: torch.Tensor | None = None
    x2: torch.Tensor | None = None

    @classmethod
    def from_array(
        cls,
        data: np.ndarray | torch.Tensor | Dataset[Any] | PreparedData,
        device: torch.device,
        dtype: torch.dtype,
        *,
        copy: bool = True,
    ) -> PreparedData:
        """Prepare raw data on ``device`` or reuse compatible prepared data.

        Parameters
        ----------
        data
            A 2D array or tensor of shape ``(n_samples, n_features)``, a dataset yielding such
            rows, or an existing :class:`PreparedData`. A :class:`PreparedData` already on
            ``device`` with ``dtype`` is returned unchanged.
        device
            The target device. ``cuda`` without an index resolves to the current CUDA device.
            Data that does not fit in device memory stays on the host and is streamed in chunks.
        dtype
            The floating-point dtype of the prepared tensor.
        copy
            Whether to copy input that would otherwise share memory with ``data``. Inputs moved
            to another device or converted to another dtype are always copied. Use
            ``copy=False`` only when ``data`` will not be modified while the prepared data is
            in use (e.g. within a single estimator call); this avoids holding a second copy
            of large host-resident arrays.

        Returns
        -------
        PreparedData
            The prepared data.
        """
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        elif device.type == "mps" and device.index is None:
            device = torch.device("mps", 0)
        if isinstance(data, PreparedData) and data.device == device and data.dtype == dtype:
            return data
        t = as_tensor(data, dtype)
        n_samples, n_features = int(t.shape[0]), int(t.shape[1])
        n_bytes = n_samples * n_features * t.element_size()

        on_device = t.device == device or _can_hold_on_device(n_bytes, device)
        if on_device and t.device != device:
            # ``copy`` guarantees a snapshot even if the transfer resolves to the same storage.
            tensor = t.to(device=device, copy=copy).contiguous()
        else:
            tensor = t.clone(memory_format=torch.contiguous_format) if copy else t.contiguous()

        return cls(
            tensor=tensor,
            device=device,
            dtype=dtype,
            on_device=on_device,
            n_samples=n_samples,
            n_features=n_features,
        )

    def resolve_chunk_size(
        self, batch_size: int | None, num_components: int = 1, *, full_covariance: bool = False
    ) -> int:
        """Budget space for feature buffers and the per-component distances or responsibilities."""
        if batch_size is not None and batch_size > 0:
            return min(batch_size, self.n_samples)
        budget = 256 * 1024**2 if self.on_device else _HOST_STREAM_TARGET_BYTES
        if self.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.device)
            budget = min(budget, free // 4)
        # Allow for a streamed input, centered and weighted residuals, and E-step temporaries.
        projection = self.n_features * num_components if full_covariance else 0
        row_bytes = (3 * self.n_features + 4 * num_components + projection) * self.tensor.element_size()
        return min(self.n_samples, max(1, budget // row_bytes))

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

    def ensure_x2(self) -> torch.Tensor | None:
        """Cache squared features for repeated diagonal fits when device memory permits."""
        if (
            self.x2 is None
            and self.on_device
            and _can_hold_on_device(self.tensor.numel() * self.tensor.element_size(), self.device)
        ):
            self.x2 = self.tensor.square()
        return self.x2

    def ensure_feature_var_mean(self, chunk_size: int, collective: Collective) -> float:
        """Return the mean population variance across features, used for Lloyd's tolerance."""
        if collective.is_distributed or self.feature_var_mean is None:
            if not collective.is_distributed and self.on_device:
                self.feature_var_mean = float(self.tensor.var(dim=0, unbiased=False).mean().item())
            else:
                mean = self.ensure_x_mean(chunk_size, collective)
                acc_dtype = torch.float64 if self.device.type != "mps" else self.dtype
                scatter = torch.zeros((), device=self.device, dtype=acc_dtype)
                for _, _, chunk in self.iter_chunks(chunk_size):
                    scatter.add_((chunk - mean).square().sum(dtype=acc_dtype))
                count = torch.tensor(self.n_samples * self.n_features, device=self.device, dtype=acc_dtype)
                variance = float((collective.all_reduce_sum(scatter) / collective.all_reduce_sum(count)).item())
                if collective.is_distributed:
                    return variance
                self.feature_var_mean = variance
        return self.feature_var_mean

    def ensure_x_mean(self, chunk_size: int, collective: Collective) -> torch.Tensor:
        """Return cached global feature mean vector on device."""
        if collective.is_distributed or self.x_mean is None:
            if not collective.is_distributed and self.on_device:
                self.x_mean = self.tensor.mean(dim=0)
            else:
                acc_dtype = torch.float64 if self.device.type != "mps" else self.dtype
                s = torch.zeros(self.n_features, device=self.device, dtype=acc_dtype)
                for _, _, x_c in self.iter_chunks(chunk_size):
                    s.add_(x_c.sum(dim=0, dtype=acc_dtype))
                n_total = torch.tensor(float(self.n_samples), device=self.device, dtype=acc_dtype)
                collective.all_reduce_sum(s)
                collective.all_reduce_sum(n_total)
                mean = (s / n_total).to(self.dtype)
                if collective.is_distributed:
                    return mean
                self.x_mean = mean
        return self.x_mean
