from __future__ import annotations

from typing import Any

import numpy as np
import torch

from torchgmm.base import ConfigurableBaseEstimator
from torchgmm.base.data import PreparedData, TensorLike
from torchgmm.base.distributed import run_with_runtime
from torchgmm.base.estimator import PredictorMixin, TransformerMixin

from .engine import fit_kmeans, predict_kmeans
from .model import KMeansModel
from .types import KMeansInitStrategy


class KMeans(
    ConfigurableBaseEstimator[KMeansModel],  # type: ignore
    TransformerMixin[TensorLike, torch.Tensor],
    PredictorMixin[TensorLike, torch.Tensor],
):
    """
    Model for clustering data into a predefined number of clusters via Lloyd's algorithm.

    Supports single CPU, single GPU, MPS, and multi-device DDP execution directly in PyTorch.
    Hardware and execution options can be passed either as direct keyword arguments or via a
    legacy ``trainer_params`` dictionary.

    Parameters
    ----------
    num_clusters
        Number of clusters to form and centroids to generate.
    init_strategy
        Centroid initialization strategy (``"kmeans++"`` or ``"random"``).
    convergence_tolerance
        Relative convergence threshold on the Frobenius norm of centroid updates, scaled by the
        mean per-feature variance of the data. Set to ``0`` to always run for ``max_epochs``.
    batch_size
        Number of datapoints per chunk during fitting and inference. If ``None``, uses the full
        dataset when it fits on the target device, or an automatic bounded chunk size when
        streaming from host memory.
    max_epochs
        Maximum number of Lloyd iterations (default: ``300``). Set to ``0`` to perform
        initialization only.
    accelerator
        Target device selector: ``"auto"`` (CUDA, then MPS, then CPU), ``"cpu"``, ``"gpu"`` /
        ``"cuda"``, ``"cuda:<index>"``, ``"mps"``, or a :class:`torch.device`.
    devices
        Device selection: ``"auto"`` (single device), ``1``, a positive integer count for local
        DDP, ``-1`` / ``"all"`` for all visible CUDA devices, or a list of CUDA device indices.
    precision
        Floating-point precision: ``32`` / ``"32"`` / ``"32-true"`` / ``torch.float32`` or
        ``64`` / ``"64"`` / ``"64-true"`` / ``torch.float64``.
    strategy
        Distributed launch strategy when ``devices > 1``: ``"auto"``, ``"ddp"``, ``"ddp_spawn"``,
        or ``"ddp_fork"`` (CPU on Linux only). When ``torch.distributed`` is already initialized
        (e.g. under ``torchrun``), the active process group is used automatically.
    enable_progress_bar
        Whether to show an optional ``tqdm`` progress bar on rank 0 during fitting.
    trainer_params
        Optional legacy dictionary of execution parameters (``accelerator``, ``devices``,
        ``max_epochs``, ``precision``, ``strategy``, ``enable_progress_bar``). Direct keyword
        arguments take precedence over entries in ``trainer_params``.

    See Also
    --------
        :class:`KMeansModel`, :class:`KMeansModelConfig`,
        :class:`~torchgmm.base.data.PreparedData`
    """

    #: The fitted PyTorch module with all estimated parameters.
    model_: KMeansModel
    #: A boolean indicating whether the model converged during training.
    converged_: bool
    #: The number of iterations the model was fitted for, excluding initialization.
    num_iter_: int
    #: The mean squared distance of all datapoints to their closest cluster centers.
    inertia_: float

    def __init__(
        self,
        num_clusters: int = 1,
        *,
        init_strategy: KMeansInitStrategy = "kmeans++",
        convergence_tolerance: float = 1e-4,
        batch_size: int | None = None,
        max_epochs: int | None = None,
        accelerator: str | torch.device | None = None,
        devices: int | list[int] | str | None = None,
        precision: int | str | torch.dtype | None = None,
        strategy: str | None = None,
        enable_progress_bar: bool | None = None,
        trainer_params: dict[str, Any] | None = None,
    ):
        super().__init__(
            default_params={"max_epochs": 300},
            user_params=trainer_params,
        )

        self.num_clusters = num_clusters
        self.init_strategy = init_strategy
        self.convergence_tolerance = convergence_tolerance
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.accelerator = str(accelerator) if isinstance(accelerator, torch.device) else accelerator
        self.devices = devices
        self.precision = 64 if precision is torch.float64 else 32 if precision is torch.float32 else precision
        self.strategy = strategy
        self.enable_progress_bar = enable_progress_bar

    def fit(self, data: TensorLike | PreparedData) -> KMeans:
        """Fit the K-Means model on ``data`` using Lloyd's algorithm."""
        config = self.runtime_config(default_max_epochs=300)
        model, converged, num_iter, inertia = run_with_runtime(
            config,
            data,
            fit_kmeans,
            num_clusters=self.num_clusters,
            init_strategy=self.init_strategy,
            convergence_tolerance=self.convergence_tolerance,
            batch_size=self.batch_size,
            max_epochs=config.max_epochs,
            enable_progress_bar=config.enable_progress_bar,
        )
        self.model_ = model
        self.converged_ = converged
        self.num_iter_ = num_iter
        if not np.isnan(inertia):
            self.inertia_ = inertia
        else:
            self.__dict__.pop("inertia_", None)
        return self

    def _prepare_inference(self, data: TensorLike | PreparedData) -> tuple[PreparedData, int]:
        config = self.runtime_config(default_max_epochs=300).single_device()
        prepared = PreparedData.from_array(data, config.device_for_rank(0), config.dtype, copy=False)
        chunk_size = prepared.resolve_chunk_size(self.batch_size, self.num_clusters)
        return prepared, chunk_size

    def predict(self, data: TensorLike | PreparedData) -> torch.Tensor:
        """Predict the closest cluster index for each datapoint."""
        prepared, chunk_size = self._prepare_inference(data)
        return predict_kmeans(prepared, self.model_, chunk_size, "assignments")

    def score(self, data: TensorLike | PreparedData) -> float:
        """Compute the average inertia (mean squared distance to closest centroid)."""
        prepared, chunk_size = self._prepare_inference(data)
        return float(predict_kmeans(prepared, self.model_, chunk_size, "inertias").mean().item())

    def score_samples(self, data: TensorLike | PreparedData) -> torch.Tensor:
        """Compute the inertia (squared distance to closest centroid) for each datapoint."""
        prepared, chunk_size = self._prepare_inference(data)
        return predict_kmeans(prepared, self.model_, chunk_size, "inertias")

    def transform(self, data: TensorLike | PreparedData) -> torch.Tensor:
        """Transform ``data`` into the cluster-distance space of shape ``[num_datapoints, num_clusters]``."""
        prepared, chunk_size = self._prepare_inference(data)
        return predict_kmeans(prepared, self.model_, chunk_size, "distances")
