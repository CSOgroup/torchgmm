from __future__ import annotations

from typing import Any

import torch

from torchgmm.base import ConfigurableBaseEstimator
from torchgmm.base.data import PreparedData, TensorLike
from torchgmm.base.estimator import PredictorMixin
from torchgmm.base.runtime import run_with_runtime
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
    passed either as direct keyword arguments (``accelerator``, ``devices``, ``max_epochs``,
    ``precision``, ``strategy``, ``enable_progress_bar``) or via a legacy ``trainer_params``
    dictionary.

    See Also
    --------
        :class:`GaussianMixtureModel`, :class:`GaussianMixtureModelConfig`
    """

    #: The fitted PyTorch module with all estimated parameters.
    model_: GaussianMixtureModel
    #: A boolean indicating whether the model converged during training.
    converged_: bool
    #: The number of iterations the model was fitted for, excluding initialization.
    num_iter_: int
    #: The average per-datapoint negative log-likelihood at the last training step.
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
        if self.trainer_params_user and "max_epochs" in self.trainer_params_user:
            return int(self.trainer_params_user["max_epochs"])
        return 300

    def fit(self, data: TensorLike | PreparedData) -> GaussianMixture:
        """Fit the Gaussian mixture on ``data`` using the EM algorithm."""
        config = self.runtime_config(default_max_epochs=100)
        model, converged, num_iter, nll, _ = run_with_runtime(
            config,
            data,
            fit_gmm,
            num_components=self.num_components,
            covariance_type=self.covariance_type,
            init_strategy=self.init_strategy,
            init_means=self.init_means,
            convergence_tolerance=self.convergence_tolerance,
            covariance_regularization=self.covariance_regularization,
            batch_size=self.batch_size,
            max_epochs=config.max_epochs,
            kmeans_max_epochs=self._kmeans_max_epochs(),
            enable_progress_bar=config.enable_progress_bar,
            return_labels=False,
        )
        self.model_ = model
        self.converged_ = converged
        self.num_iter_ = num_iter
        self.nll_ = nll
        return self

    def fit_predict(self, data: TensorLike | PreparedData) -> torch.Tensor:
        """Fit the Gaussian mixture on ``data`` and return component predictions."""
        config = self.runtime_config(default_max_epochs=100)
        model, converged, num_iter, nll, labels = run_with_runtime(
            config,
            data,
            fit_gmm,
            num_components=self.num_components,
            covariance_type=self.covariance_type,
            init_strategy=self.init_strategy,
            init_means=self.init_means,
            convergence_tolerance=self.convergence_tolerance,
            covariance_regularization=self.covariance_regularization,
            batch_size=self.batch_size,
            max_epochs=config.max_epochs,
            kmeans_max_epochs=self._kmeans_max_epochs(),
            enable_progress_bar=config.enable_progress_bar,
            return_labels=True,
        )
        self.model_ = model
        self.converged_ = converged
        self.num_iter_ = num_iter
        self.nll_ = nll
        if labels is not None:
            return labels
        return self.predict(data)

    def _prepare_inference(self, data: TensorLike | PreparedData) -> tuple[PreparedData, int]:
        config = self.runtime_config(default_max_epochs=100).single_device()
        prepared = PreparedData.from_array(data, config.device_for_rank(0), config.dtype)
        chunk_size = self.batch_size or prepared.n_samples
        return prepared, chunk_size

    def sample(self, num_datapoints: int) -> torch.Tensor:
        """Sample ``num_datapoints`` datapoints from the fitted Gaussian mixture."""
        return self.model_.sample(num_datapoints)

    def score(self, data: TensorLike | PreparedData) -> float:
        """Compute the average negative log-likelihood (NLL) of ``data``."""
        prepared, chunk_size = self._prepare_inference(data)
        _, nll = predict_proba_and_nll(prepared, self.model_, chunk_size, need_proba=False, need_nll=True)
        assert nll is not None
        return float(nll.mean().item())

    def score_samples(self, data: TensorLike | PreparedData) -> torch.Tensor:
        """Compute the per-datapoint negative log-likelihood (NLL) for ``data``."""
        prepared, chunk_size = self._prepare_inference(data)
        _, nll = predict_proba_and_nll(prepared, self.model_, chunk_size, need_proba=False, need_nll=True)
        assert nll is not None
        return nll

    def predict(self, data: TensorLike | PreparedData) -> torch.Tensor:
        """Compute the most likely component index for each datapoint."""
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
