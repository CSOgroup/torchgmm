from __future__ import annotations

import logging
import os
import sys
import warnings
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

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

# Legacy Lightning trainer_params keys that are either supported or harmlessly ignored.
_SUPPORTED_TRAINER_PARAMS = {
    "accelerator",
    "devices",
    "max_epochs",
    "precision",
    "strategy",
    "enable_progress_bar",
}
_BENIGN_LEGACY_TRAINER_PARAMS = {
    "enable_model_summary",
    "enable_checkpointing",
    "logger",
    "log_every_n_steps",
}


def _resolve_accelerator_and_devices(
    accelerator: str | torch.device | None,
    devices: int | list[int] | tuple[int, ...] | str | None,
    dtype: torch.dtype,
) -> tuple[str, list[int | None]]:
    """Resolve user-friendly ``accelerator`` and ``devices`` into ``(device_type, device_ids)``."""
    explicit_device_id: int | None = None
    auto_accelerator = accelerator is None or accelerator == "auto"

    if isinstance(accelerator, torch.device):
        acc = accelerator.type
        explicit_device_id = accelerator.index
    elif auto_accelerator:
        if torch.cuda.is_available():
            acc = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and dtype != torch.float64:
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

    if explicit_device_id is not None:
        if devices not in (None, "auto", 1):
            raise ValueError(
                f"Cannot combine explicit device index in accelerator={accelerator!r} with devices={devices!r}."
            )
        if acc == "cuda":
            available = torch.cuda.device_count()
            if explicit_device_id < 0 or explicit_device_id >= available:
                raise ValueError(
                    f"Invalid CUDA device index {explicit_device_id}; available devices: 0..{available - 1}."
                )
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
        return len(self.device_ids)

    def device_for_rank(self, rank: int = 0) -> torch.device:
        if self.device_type == "cuda":
            idx = self.device_ids[rank % len(self.device_ids)]
            return torch.device(f"cuda:{0 if idx is None else idx}")
        if self.device_type == "mps":
            return torch.device("mps")
        return torch.device("cpu")

    def device_for_external_rank(self) -> torch.device:
        """Resolve the device for a caller running inside an externally initialized process group (e.g. ``torchrun``)."""
        if self.device_type == "cuda":
            local_rank_env = os.environ.get("LOCAL_RANK")
            if local_rank_env is not None:
                return torch.device(f"cuda:{int(local_rank_env)}")
            return torch.device(f"cuda:{torch.cuda.current_device()}")
        if self.device_type == "mps":
            return torch.device("mps")
        return torch.device("cpu")

    def single_device(self) -> RuntimeConfig:
        """Return a single-device config (used for inference after multi-process training)."""
        if dist.is_available() and dist.is_initialized() and self.device_type == "cuda":
            dev = self.device_for_external_rank()
            first_id: int | None = dev.index
        else:
            first_id = self.device_ids[0]
        return RuntimeConfig(
            device_type=self.device_type,
            device_ids=(first_id,),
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
        unsupported = sorted(
            k
            for k, v in tp.items()
            if k not in _SUPPORTED_TRAINER_PARAMS and not (k in _BENIGN_LEGACY_TRAINER_PARAMS and v in (False, None, 1))
        )
        if unsupported:
            warnings.warn(
                f"Ignoring unsupported `trainer_params` keys in the pure-PyTorch backend: {unsupported}. "
                "For multi-node training, initialize a process group with `torch.distributed.init_process_group()`.",
                UserWarning,
                stacklevel=3,
            )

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

        device_type, device_ids = _resolve_accelerator_and_devices(eff_acc, eff_devices, dtype)
        if device_type == "mps" and dtype == torch.float64:
            raise ValueError("MPS does not support float64 precision. Use precision=32 or accelerator='cpu'.")

        eff_strategy_str = "auto" if eff_strategy is None else str(eff_strategy).lower()
        if eff_strategy_str not in ("auto", "ddp", "ddp_spawn", "ddp_fork"):
            raise ValueError(
                f"Unsupported strategy={eff_strategy!r}. Expected 'auto', 'ddp', 'ddp_spawn', or 'ddp_fork'."
            )

        if len(device_ids) > 1 and eff_strategy_str == "ddp_fork":
            if device_type == "cuda":
                raise ValueError(
                    "strategy='ddp_fork' is only supported on CPU (forking after CUDA initialization is unsafe); "
                    "use strategy='ddp' or strategy='ddp_spawn' for CUDA."
                )
            if sys.platform != "linux":
                raise ValueError("strategy='ddp_fork' is only supported on Linux; use strategy='ddp_spawn'.")

        return cls(
            device_type=device_type,
            device_ids=tuple(device_ids),
            dtype=dtype,
            max_epochs=int(eff_max_epochs),
            strategy=eff_strategy_str,
            enable_progress_bar=bool(eff_prog_bar),
        )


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


def make_progress_bar(total: int, desc: str, enabled: bool, rank: int) -> _ProgressBar:
    """Create a progress bar on rank 0 when ``enabled`` is True."""
    return _ProgressBar(total=total, desc=desc, enabled=enabled and rank == 0)
