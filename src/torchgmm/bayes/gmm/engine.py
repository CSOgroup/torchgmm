from __future__ import annotations

import math
import warnings

import torch

from torchgmm.base.data import PreparedData
from torchgmm.base.distributed import Collective
from torchgmm.base.runtime import make_progress_bar
from torchgmm.bayes.core import CovarianceType, cholesky_precision, log_normal
from torchgmm.bayes.core._jit import jit_log_normal
from torchgmm.clustering.kmeans.engine import kmeans_lloyd, kmeans_plus_plus_init
from torchgmm.clustering.kmeans.model import centroid_distances

from .model import GaussianMixtureModel, GaussianMixtureModelConfig


def _can_expand(means: torch.Tensor, precisions: torch.Tensor, covariance_type: CovarianceType) -> bool:
    """Avoid subtracting large, nearly equal terms in the quadratic and the variance."""
    if covariance_type == "tied":
        return False
    if covariance_type in ("diag", "spherical") and not torch.isfinite(precisions.square()).all():
        return False
    if covariance_type == "full":
        scaled = torch.bmm(means.abs().unsqueeze(1), precisions.abs())
    elif covariance_type == "diag":
        scaled = means * precisions
    else:
        scaled = means * precisions[:, None]
    # Error from the squared terms grows as eps * (mean / std)**2.
    return bool(scaled.abs().amax() <= 16)


class _Moments:
    """Weighted moments about fixed reference means, additive across batches and ranks."""

    def __init__(self, reference: torch.Tensor, covariance_type: CovarianceType, *, use_expansion: bool = False):
        self.reference = reference
        self.raw = use_expansion and covariance_type in ("diag", "spherical")
        self.covariance_type = covariance_type
        k, d = reference.shape
        self.count = reference.new_zeros(k)
        self.offset = reference.new_zeros((k, d))
        if covariance_type == "full":
            self.scatter = reference.new_zeros((k, d, d))
        elif covariance_type == "tied":
            self.scatter = reference.new_zeros((d, d))
        else:
            self.scatter = reference.new_zeros((k, d))

    def add_assigned(self, x: torch.Tensor, labels: torch.Tensor) -> None:
        """Accumulate the initial partition, including centers chosen by K-Means++."""
        self.count.add_(torch.bincount(labels, minlength=len(self.count)))
        residual = x - self.reference[labels]
        self.offset.index_add_(0, labels, residual)
        if self.covariance_type == "tied":
            self.scatter.addmm_(residual.t(), residual)
        elif self.covariance_type == "full":
            for i in range(len(self.count)):
                diff = residual[labels == i]
                self.scatter[i].addmm_(diff.t(), diff)
        else:
            self.scatter.index_add_(0, labels, residual.square())

    def add_weighted(self, x: torch.Tensor, resp: torch.Tensor, x2: torch.Tensor | None = None) -> None:
        self.count.add_(resp.sum(dim=0))
        if self.raw:
            self.offset.addmm_(resp.t(), x)
            self.scatter.addmm_(resp.t(), x2 if x2 is not None else x.square())
            return
        for i in range(len(self.count)):
            diff = x - self.reference[i]
            weighted = diff * resp[:, i : i + 1]
            self.offset[i].add_(weighted.sum(dim=0))
            if self.covariance_type == "full":
                self.scatter[i].addmm_(weighted.t(), diff)
            elif self.covariance_type == "tied":
                self.scatter.addmm_(weighted.t(), diff)
            else:
                self.scatter[i].add_((weighted * diff).sum(dim=0))

    def finalize(
        self, collective: Collective, reg: float, *, update_means: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        count = collective.all_reduce_sum(self.count)
        scatter = collective.all_reduce_sum(self.scatter)
        eps = 10.0 * torch.finfo(count.dtype).eps
        safe_count = count.clamp_min(eps)
        priors = safe_count / safe_count.sum()
        valid = count > eps
        means = self.reference
        if update_means:
            offset = collective.all_reduce_sum(self.offset)
            shift = torch.where(valid[:, None], offset / safe_count[:, None], 0.0)
            means = torch.where(valid[:, None], shift, means) if self.raw else means + shift
            # Translate the scatter to the updated means. Empty components contribute
            # no correction, even when their priors are floored.
            if self.covariance_type == "tied":
                scatter.addmm_(offset.t(), shift, alpha=-1)
            elif self.covariance_type == "full":
                scatter.baddbmm_(offset.unsqueeze(2), shift.unsqueeze(1), alpha=-1)
            else:
                scatter.addcmul_(offset, shift, value=-1)

        if self.covariance_type in ("diag", "spherical"):
            covars = torch.where(valid[:, None], scatter / safe_count[:, None], 0.0)
            if self.covariance_type == "spherical":
                covars = covars.mean(dim=1)
            covars.clamp_min_(0.0).add_(reg)
        else:
            if self.covariance_type == "tied":
                covars = scatter / count.sum()
            else:
                covars = torch.where(valid[:, None, None], scatter / safe_count[:, None, None], 0.0)
            covars = 0.5 * (covars + covars.transpose(-1, -2))
            covars.diagonal(dim1=-2, dim2=-1).add_(reg)
        return priors, means, covars


def _init_gmm_params(
    prepared: PreparedData,
    k: int,
    covariance_type: CovarianceType,
    init_strategy: str,
    init_means: torch.Tensor | None,
    reg: float,
    chunk_size: int,
    kmeans_max_epochs: int,
    collective: Collective,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if init_means is None and init_strategy == "random":
        reference = prepared.ensure_x_mean(chunk_size, collective).expand(k, -1)
        moments = _Moments(reference, covariance_type)
        for _, _, x in prepared.iter_chunks(chunk_size):
            resp = torch.rand((len(x), k), device=x.device, dtype=x.dtype)
            resp.div_(resp.sum(dim=1, keepdim=True))
            moments.add_weighted(x, resp)
        priors, means, covars = moments.finalize(collective, reg)
    else:
        if init_means is not None:
            centers = init_means.to(device=prepared.device, dtype=prepared.dtype)
        else:
            centers = kmeans_plus_plus_init(prepared, k, chunk_size, collective=collective)
            if init_strategy == "kmeans":
                centers, _, _ = kmeans_lloyd(
                    prepared, centers, chunk_size, max_epochs=kmeans_max_epochs, collective=collective
                )
        reference = centers
        if init_means is not None:
            # Supplied centers define the partition but can be far from its observations.
            dtype = torch.float64 if prepared.device.type != "mps" else prepared.dtype
            sums = centers.new_zeros(centers.shape, dtype=dtype)
            counts = centers.new_zeros(k, dtype=torch.int64)
            for _, _, x in prepared.iter_chunks(chunk_size):
                labels = centroid_distances(x, centers).argmin(dim=1)
                sums.index_add_(0, labels, x.to(dtype))
                counts.add_(torch.bincount(labels, minlength=k))
            collective.all_reduce_sum(sums)
            collective.all_reduce_sum(counts)
            assigned_means = (sums / counts.clamp_min(1)[:, None]).to(centers)
            valid = (counts[:, None] > 0) & torch.isfinite(assigned_means)
            reference = torch.where(valid, assigned_means, centers)
        moments = _Moments(reference, covariance_type)
        for _, _, x in prepared.iter_chunks(chunk_size):
            moments.add_assigned(x, centroid_distances(x, centers).argmin(dim=1))
        priors, means, covars = moments.finalize(collective, reg, update_means=init_means is not None)
    return priors, means, cholesky_precision(covars, covariance_type)


@torch.no_grad()
def fit_gmm(
    prepared: PreparedData,
    *,
    num_components: int,
    covariance_type: CovarianceType,
    init_strategy: str,
    init_means: torch.Tensor | None,
    convergence_tolerance: float,
    covariance_regularization: float,
    batch_size: int | None,
    max_epochs: int,
    kmeans_max_epochs: int,
    enable_progress_bar: bool = False,
    return_labels: bool = False,
    collective: Collective | None = None,
) -> tuple[GaussianMixtureModel, bool, int, float, torch.Tensor | None]:
    """Fit a mixture with one pass over the local data per EM iteration."""
    coll = collective or Collective.single()
    chunk_size = prepared.resolve_chunk_size(batch_size, num_components, full_covariance=covariance_type == "full")
    acc_dtype = torch.float64 if prepared.device.type != "mps" else prepared.dtype
    count = torch.tensor(prepared.n_samples, device=prepared.device, dtype=acc_dtype)
    n_total = coll.all_reduce_sum(count)
    priors, means, precisions = _init_gmm_params(
        prepared,
        num_components,
        covariance_type,
        init_strategy,
        init_means,
        covariance_regularization,
        chunk_size,
        kmeans_max_epochs,
        coll,
    )
    squared = prepared.ensure_x2() if covariance_type in ("diag", "spherical") else None
    prev_nll = float("inf")
    converged = False
    num_iter = 0
    pbar = make_progress_bar(max_epochs, desc="GaussianMixture", enabled=enable_progress_bar, rank=coll.rank)
    try:
        for num_iter in range(1, max_epochs + 1):
            use_expansion = _can_expand(means, precisions, covariance_type)
            moments = _Moments(means, covariance_type, use_expansion=use_expansion)
            log_priors = priors.log()
            nll_sum = torch.zeros((), device=prepared.device, dtype=acc_dtype)
            for start, end, x in prepared.iter_chunks(chunk_size):
                x2 = squared[start:end] if squared is not None else None
                log_joint = jit_log_normal(x, means, precisions, covariance_type, use_expansion, x2) + log_priors
                log_prob = torch.logsumexp(log_joint, dim=1, keepdim=True)
                nll_sum.sub_(log_prob.sum(dtype=acc_dtype))
                moments.add_weighted(x, (log_joint - log_prob).exp(), x2)

            nll = float((coll.all_reduce_sum(nll_sum) / n_total).item())
            if not math.isfinite(nll):
                warnings.warn(
                    f"GaussianMixture encountered non-finite NLL ({nll}) at iteration {num_iter}; stopping early.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break
            priors, means, covars = moments.finalize(coll, covariance_regularization)
            precisions = cholesky_precision(covars, covariance_type)
            pbar.update(1, nll=nll)
            if convergence_tolerance > 0 and prev_nll - nll < convergence_tolerance:
                converged = True
                break
            prev_nll = nll
    finally:
        pbar.close()

    # Score the parameters after the final M-step and reuse this pass for fit_predict.
    labels = torch.empty(prepared.n_samples, dtype=torch.int64) if return_labels and not coll.is_distributed else None
    nll_sum = torch.zeros((), device=prepared.device, dtype=acc_dtype)
    log_priors = priors.log()
    for start, end, x in prepared.iter_chunks(chunk_size):
        log_joint = log_normal(x, means, precisions, covariance_type) + log_priors
        nll_sum.sub_(log_joint.logsumexp(dim=1).sum(dtype=acc_dtype))
        if labels is not None:
            labels[start:end] = log_joint.argmax(dim=1).cpu()
    nll = float((coll.all_reduce_sum(nll_sum) / n_total).item())

    config = GaussianMixtureModelConfig(num_components, prepared.n_features, covariance_type)
    with torch.random.fork_rng(devices=[]):
        model = GaussianMixtureModel(config).to(dtype=prepared.dtype)
    model.component_probs.copy_(priors)
    model.means.copy_(means)
    model.precisions_cholesky.copy_(precisions)
    return model, converged, num_iter, nll, labels


@torch.no_grad()
def predict_labels(
    prepared: PreparedData,
    priors: torch.Tensor,
    means: torch.Tensor,
    precisions_cholesky: torch.Tensor,
    covariance_type: CovarianceType,
    chunk_size: int,
) -> torch.Tensor:
    """Predict most likely component indices as a CPU int64 tensor."""
    out = torch.empty(prepared.n_samples, dtype=torch.int64)
    log_priors = priors.log()
    for start, end, x in prepared.iter_chunks(chunk_size):
        log_joint = log_normal(x, means, precisions_cholesky, covariance_type) + log_priors
        out[start:end] = log_joint.argmax(dim=1).cpu()
    return out


@torch.no_grad()
def predict_proba_and_nll(
    prepared: PreparedData,
    model: GaussianMixtureModel,
    chunk_size: int,
    *,
    need_proba: bool = True,
    need_nll: bool = True,
    reduce_nll: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute probabilities and per-sample NLL, or reduce NLL to its mean on the target device."""
    n = prepared.n_samples
    k = model.config.num_components
    log_priors = model.component_probs.to(prepared.device, prepared.dtype).log()
    means = model.means.to(prepared.device, prepared.dtype)
    precisions = model.precisions_cholesky.to(prepared.device, prepared.dtype)
    probs_out = torch.empty((n, k), dtype=prepared.dtype) if need_proba else None
    if reduce_nll:
        dtype = torch.float64 if prepared.device.type != "mps" else prepared.dtype
        nll_out = torch.zeros((), device=prepared.device, dtype=dtype)
    else:
        nll_out = torch.empty(n, dtype=prepared.dtype) if need_nll else None
    for start, end, x in prepared.iter_chunks(chunk_size):
        log_joint = log_normal(x, means, precisions, model.config.covariance_type) + log_priors
        log_prob = log_joint.logsumexp(dim=1, keepdim=True)
        if probs_out is not None:
            probs_out[start:end] = (log_joint - log_prob).exp().cpu()
        if nll_out is not None:
            if reduce_nll:
                nll_out.sub_(log_prob.sum(dtype=nll_out.dtype))
            else:
                nll_out[start:end] = -log_prob.squeeze(1).cpu()
    if reduce_nll and nll_out is not None:
        nll_out.div_(n)
    return probs_out, nll_out


def estimate_gaussian_covariances(
    data: torch.Tensor,
    responsibilities: torch.Tensor,
    means: torch.Tensor,
    covariance_type: CovarianceType,
    reg: float = 1e-6,
) -> torch.Tensor:
    """Compute covariance about the supplied component means."""
    moments = _Moments(means, covariance_type)
    moments.add_weighted(data, responsibilities)
    return moments.finalize(Collective.single(), reg, update_means=False)[2]
