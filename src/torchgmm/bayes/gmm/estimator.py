from __future__ import annotations

from typing import Any

import torch

from torchgmm.base import ConfigurableBaseEstimator
from torchgmm.base.data import PreparedData, TensorLike
from torchgmm.base.distributed import run_with_runtime
from torchgmm.base.estimator import PredictorMixin
from torchgmm.bayes.core import CovarianceType

from .engine import fit_gmm, predict_labels, predict_proba_and_nll
from .model import GaussianMixtureModel
from .types import GaussianMixtureInitStrategy


class GaussianMixture(
    ConfigurableBaseEstimator[GaussianMixtureModel],  # type: ignore
    PredictorMixin[TensorLike, torch.Tensor],
):
    """
    Probabilistic model assuming that data is generated from a mixture of Gaussians.

    Parameters are estimated via single-pass EM directly in PyTorch, supporting single CPU,
    single GPU, MPS, and multi-device DDP execution. Hardware and execution options can be
    passed either as direct keyword arguments or via a legacy ``trainer_params`` dictionary.

    Parameters
    ----------
    num_components
        Number of Gaussian components in the mixture.
    covariance_type
        Type of covariance parameters to use (``"spherical"``, ``"diag"``, ``"tied"``, or
        ``"full"``).
    init_strategy
        Strategy used to initialize component means and covariances (``"kmeans"``,
        ``"kmeans++"``, or ``"random"``). Ignored if ``init_means`` is provided.
    init_means
        Optional initial component means of shape ``[num_components, num_features]``.
    convergence_tolerance
        Minimum decrease in average negative log-likelihood required to continue EM iterations.
        Set to ``0`` to always run for ``max_epochs``.
    covariance_regularization
        Non-negative regularization added to the diagonal of covariance matrices to ensure
        positive-definiteness.
    batch_size
        Number of datapoints per chunk during fitting and inference. If ``None``, uses the full
        dataset when it fits on the target device, or an automatic bounded chunk size when
        streaming from host memory.
    max_epochs
        Maximum number of EM iterations (default: ``100``).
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
        :class:`GaussianMixtureModel`, :class:`GaussianMixtureModelConfig`,
        :class:`~torchgmm.base.data.PreparedData`
    """

    #: The fitted PyTorch module with all estimated parameters.
    model_: GaussianMixtureModel
    #: A boolean indicating whether the model converged during training.
    converged_: bool
    #: The number of iterations the model was fitted for, excluding initialization.
    num_iter_: int
    #: The average per-datapoint negative log-likelihood of the fitted parameters.
    nll_: float

    def __init__(
        self,
        num_components: int = 1,
        *,
        covariance_type: CovarianceType = "diag",
        init_strategy: GaussianMixtureInitStrategy = "kmeans",
        init_means: torch.Tensor | None = None,
        convergence_tolerance: float = 1e-3,
        covariance_regularization: float = 1e-6,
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
            default_params={"max_epochs": 100},
            user_params=trainer_params,
        )

        self.num_components = num_components
        self.covariance_type = covariance_type
        self.init_strategy = init_strategy
        self.init_means = init_means
        self.convergence_tolerance = convergence_tolerance
        self.covariance_regularization = covariance_regularization
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.accelerator = str(accelerator) if isinstance(accelerator, torch.device) else accelerator
        self.devices = devices
        self.precision = 64 if precision is torch.float64 else 32 if precision is torch.float32 else precision
        self.strategy = strategy
        self.enable_progress_bar = enable_progress_bar

    def _kmeans_max_epochs(self) -> int:
        if self.max_epochs is not None:
            return int(self.max_epochs)
        if self.trainer_params and "max_epochs" in self.trainer_params:
            return int(self.trainer_params["max_epochs"])
        return 300

    def _fit_kwargs(self, config: Any, *, return_labels: bool) -> dict[str, Any]:
        return {
            "num_components": self.num_components,
            "covariance_type": self.covariance_type,
            "init_strategy": self.init_strategy,
            "init_means": self.init_means,
            "convergence_tolerance": self.convergence_tolerance,
            "covariance_regularization": self.covariance_regularization,
            "batch_size": self.batch_size,
            "max_epochs": config.max_epochs,
            "kmeans_max_epochs": self._kmeans_max_epochs(),
            "enable_progress_bar": config.enable_progress_bar,
            "return_labels": return_labels,
        }

    def fit(self, data: TensorLike | PreparedData) -> GaussianMixture:
        """Fit the Gaussian mixture on ``data`` using the EM algorithm."""
        self._fit_with_runtime(data, return_labels=False)
        return self

    def fit_predict(self, data: TensorLike | PreparedData) -> torch.Tensor:
        """Fit the Gaussian mixture on ``data`` and return component predictions."""
        if (
            type(self).fit is not GaussianMixture.fit
            or type(self).predict is not GaussianMixture.predict
            or type(self).predict_proba is not GaussianMixture.predict_proba
        ):
            return self.fit(data).predict(data)
        labels = self._fit_with_runtime(data, return_labels=True)
        return self.predict(data) if labels is None else labels

    def _fit_with_runtime(self, data: TensorLike | PreparedData, *, return_labels: bool) -> torch.Tensor | None:
        config = self.runtime_config(default_max_epochs=100)
        model, converged, num_iter, nll, labels = run_with_runtime(
            config, data, fit_gmm, **self._fit_kwargs(config, return_labels=return_labels)
        )
        self.model_ = model
        self.converged_ = converged
        self.num_iter_ = num_iter
        self.nll_ = nll
        return labels

    def _prepare_inference(self, data: TensorLike | PreparedData) -> tuple[PreparedData, int]:
        config = self.runtime_config(default_max_epochs=100).single_device()
        prepared = PreparedData.from_array(data, config.device_for_rank(0), config.dtype, copy=False)
        chunk_size = prepared.resolve_chunk_size(self.batch_size, self.num_components)
        return prepared, chunk_size

    def sample(self, num_datapoints: int) -> torch.Tensor:
        """Sample ``num_datapoints`` datapoints from the fitted Gaussian mixture."""
        return self.model_.sample(num_datapoints)

    def score(self, data: TensorLike | PreparedData) -> float:
        """Compute the average negative log-likelihood (NLL) of ``data``."""
        prepared, chunk_size = self._prepare_inference(data)
        _, nll = predict_proba_and_nll(prepared, self.model_, chunk_size, need_proba=False, reduce_nll=True)
        assert nll is not None
        return float(nll.item())

    def score_samples(self, data: TensorLike | PreparedData) -> torch.Tensor:
        """Compute the per-datapoint negative log-likelihood (NLL) for ``data``."""
        prepared, chunk_size = self._prepare_inference(data)
        _, nll = predict_proba_and_nll(prepared, self.model_, chunk_size, need_proba=False, need_nll=True)
        assert nll is not None
        return nll

    def predict(self, data: TensorLike | PreparedData) -> torch.Tensor:
        """Compute the most likely component index for each datapoint."""
        if type(self).predict_proba is not GaussianMixture.predict_proba:
            return self.predict_proba(data).argmax(dim=1)
        prepared, chunk_size = self._prepare_inference(data)
        device = prepared.device
        dtype = prepared.dtype
        priors = self.model_.component_probs.to(device=device, dtype=dtype)
        means = self.model_.means.to(device=device, dtype=dtype)
        prec_chol = self.model_.precisions_cholesky.to(device=device, dtype=dtype)
        return predict_labels(prepared, priors, means, prec_chol, self.model_.config.covariance_type, chunk_size)

    def predict_proba(self, data: TensorLike | PreparedData) -> torch.Tensor:
        """Compute component assignment probabilities of shape ``[num_datapoints, num_components]``."""
        prepared, chunk_size = self._prepare_inference(data)
        probs, _ = predict_proba_and_nll(prepared, self.model_, chunk_size, need_proba=True, need_nll=False)
        assert probs is not None
        return probs
