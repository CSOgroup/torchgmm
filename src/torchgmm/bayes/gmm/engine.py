from __future__ import annotations

import math

import torch

from torchgmm.base.runtime import Collective, PreparedData, make_progress_bar
from torchgmm.bayes.core import cholesky_precision
from torchgmm.clustering.kmeans.engine import kmeans_lloyd, kmeans_plus_plus_init

from .model import GaussianMixtureModel, GaussianMixtureModelConfig


@torch.no_grad()
def _log_normal(
    x: torch.Tensor,
    x2: torch.Tensor | None,
    x_norm2: torch.Tensor | None,
    means: torch.Tensor,
    precisions_cholesky: torch.Tensor,
    covariance_type: str,
) -> torch.Tensor:
    n_features = x.size(1)
    if covariance_type == "full":
        k = means.size(0)
        mu_p = torch.bmm(means.unsqueeze(1), precisions_cholesky).squeeze(1)
        if x.size(0) * k * n_features * x.element_size() <= 128 * 1024 * 1024:
            l_all = precisions_cholesky.permute(1, 0, 2).reshape(n_features, k * n_features)
            proj = x.matmul(l_all).view(x.size(0), k, n_features)
            proj.sub_(mu_p.unsqueeze(0))
            log_prob = proj.square_().sum(dim=-1)
        else:
            log_prob = x.new_empty((x.size(0), k))
            for i in range(k):
                inner = x.matmul(precisions_cholesky[i]) - mu_p[i]
                log_prob[:, i] = inner.square().sum(dim=1)
        logdet = precisions_cholesky.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
    elif covariance_type == "tied":
        a = x.matmul(precisions_cholesky)
        b = means.matmul(precisions_cholesky)
        a_norm2 = a.square().sum(dim=1, keepdim=True)
        b_norm2 = b.square().sum(dim=1).unsqueeze(0)
        log_prob = (a_norm2 + b_norm2 - 2.0 * a.matmul(b.t())).clamp_min_(0.0)
        logdet = precisions_cholesky.diagonal().log().sum()
    elif covariance_type == "diag":
        precisions = precisions_cholesky.square()
        x_sq = x2 if x2 is not None else x.square()
        x_prob = x_sq.matmul(precisions.t())
        m_prob = (means.square() * precisions).sum(dim=1)
        xm_prob = x.matmul((means * precisions).t())
        log_prob = x_prob - 2.0 * xm_prob + m_prob
        logdet = precisions_cholesky.log().sum(dim=1)
    else:  # spherical
        precisions = precisions_cholesky.square()
        xn2 = x_norm2 if x_norm2 is not None else (x * x).sum(dim=1)
        x_prob = xn2.unsqueeze(1) * precisions.unsqueeze(0)
        m_prob = means.square().sum(dim=1) * precisions
        xm_prob = x.matmul(means.t()) * precisions.unsqueeze(0)
        log_prob = x_prob - 2.0 * xm_prob + m_prob
        logdet = precisions_cholesky.log() * n_features

    constant = math.log(2.0 * math.pi) * n_features
    return logdet - 0.5 * (constant + log_prob)


def _finalize_covariances(
    covariance_type: str,
    reg: float,
    nk: torch.Tensor,
    means: torch.Tensor,
    *,
    sum_x2: torch.Tensor | None = None,
    xtx: torch.Tensor | None = None,
    n_total: float = 0.0,
    centered_full_cov: torch.Tensor | None = None,
) -> torch.Tensor:
    k = means.shape[0]
    dtype = means.dtype
    nk_safe = nk.clamp_min(10.0 * torch.finfo(dtype).eps)

    if covariance_type == "diag":
        assert sum_x2 is not None
        return (sum_x2 / nk_safe.unsqueeze(1) - means.square()).clamp_min_(0.0) + reg
    if covariance_type == "spherical":
        assert sum_x2 is not None
        return (sum_x2 / nk_safe.unsqueeze(1) - means.square()).mean(dim=1).clamp_min_(0.0) + reg
    if covariance_type == "tied":
        assert xtx is not None
        avg_x2 = xtx / n_total
        avg_means2 = (nk_safe.unsqueeze(1) * means).t().matmul(means) / n_total
        covars = avg_x2 - avg_means2
        covars = 0.5 * (covars + covars.t())
        covars.diagonal().add_(reg)
        return covars

    # covariance_type == "full"
    assert centered_full_cov is not None
    covars = centered_full_cov / nk_safe.view(k, 1, 1)
    covars = 0.5 * (covars + covars.transpose(-1, -2))
    covars.diagonal(dim1=-2, dim2=-1).add_(reg)
    return covars


@torch.no_grad()
def _init_gmm_params(
    prepared: PreparedData,
    k: int,
    covariance_type: str,
    init_strategy: str,
    init_means: torch.Tensor | None,
    reg: float,
    chunk_size: int,
    kmeans_max_epochs: int,
    n_total: float,
    collective: Collective,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = prepared.device
    dtype = prepared.dtype
    d = prepared.n_features
    x2_full = prepared.ensure_x2() if covariance_type in ("diag", "spherical") else None
    xtx = prepared.ensure_xtx(chunk_size, collective=collective) if covariance_type == "tied" else None

    if init_means is not None:
        means: torch.Tensor | None = init_means.to(device=device, dtype=dtype).clone()
        use_hard_assign = True
    elif init_strategy in ("kmeans", "kmeans++"):
        centroids = kmeans_plus_plus_init(prepared, k, chunk_size, collective=collective)
        if init_strategy == "kmeans":
            centroids, _, _, _ = kmeans_lloyd(
                prepared,
                centroids,
                chunk_size,
                max_epochs=kmeans_max_epochs,
                collective=collective,
                enable_progress_bar=False,
            )
        means = centroids
        use_hard_assign = True
    else:
        means = None
        use_hard_assign = False

    nk = torch.zeros(k, device=device, dtype=dtype)
    sum_x = torch.zeros((k, d), device=device, dtype=dtype)
    sum_x2 = torch.zeros((k, d), device=device, dtype=dtype) if covariance_type in ("diag", "spherical") else None
    centered_full_cov = torch.zeros((k, d, d), device=device, dtype=dtype) if covariance_type == "full" else None

    if use_hard_assign:
        assert means is not None
        ref_means = means
        c_norm2 = (ref_means * ref_means).sum(dim=1).unsqueeze(0)
        for start, end, x_c in prepared.iter_chunks(chunk_size):
            dists = c_norm2 - 2.0 * (x_c @ ref_means.t())
            assign = dists.argmin(dim=1)
            counts = torch.bincount(assign, minlength=k).to(dtype)
            nk.add_(counts)
            if init_means is not None:
                sum_x.index_add_(0, assign, x_c)
            if covariance_type in ("diag", "spherical"):
                assert sum_x2 is not None
                x2_c = x2_full[start:end] if x2_full is not None else x_c.square()
                sum_x2.index_add_(0, assign, x2_c)
            elif covariance_type == "full":
                assert centered_full_cov is not None
                for i in range(k):
                    mask = assign == i
                    if mask.any():
                        diff = x_c[mask] - ref_means[i]
                        centered_full_cov[i].addmm_(diff.t(), diff)

        collective.all_reduce_sum(nk)
        if init_means is not None:
            collective.all_reduce_sum(sum_x)
        if sum_x2 is not None:
            collective.all_reduce_sum(sum_x2)
        if centered_full_cov is not None:
            collective.all_reduce_sum(centered_full_cov)

        nk_safe = nk.clamp_min(10.0 * torch.finfo(dtype).eps)
        if init_means is not None:
            means = sum_x / nk_safe.unsqueeze(1)
            if covariance_type == "full":
                assert centered_full_cov is not None
                delta = means - ref_means
                centered_full_cov.sub_(nk_safe.view(k, 1, 1) * (delta.unsqueeze(2) * delta.unsqueeze(1)))
    else:
        ref_mean = prepared.ensure_x_mean(chunk_size, collective=collective) if covariance_type == "full" else None
        for start, end, x_c in prepared.iter_chunks(chunk_size):
            b = end - start
            resp = torch.rand((b, k), device=device, dtype=dtype)
            resp.div_(resp.sum(dim=1, keepdim=True))
            nk.add_(resp.sum(dim=0))
            sum_x.addmm_(resp.t(), x_c)
            if covariance_type in ("diag", "spherical"):
                assert sum_x2 is not None
                x2_c = x2_full[start:end] if x2_full is not None else x_c.square()
                sum_x2.addmm_(resp.t(), x2_c)
            elif covariance_type == "full":
                assert centered_full_cov is not None and ref_mean is not None
                xc = x_c - ref_mean
                buf = torch.empty_like(xc)
                for i in range(k):
                    torch.mul(xc, resp[:, i : i + 1], out=buf)
                    centered_full_cov[i].addmm_(buf.t(), xc)

        collective.all_reduce_sum(nk)
        collective.all_reduce_sum(sum_x)
        if sum_x2 is not None:
            collective.all_reduce_sum(sum_x2)
        if centered_full_cov is not None:
            collective.all_reduce_sum(centered_full_cov)

        nk_safe = nk.clamp_min(10.0 * torch.finfo(dtype).eps)
        means = sum_x / nk_safe.unsqueeze(1)
        if covariance_type == "full":
            assert centered_full_cov is not None and ref_mean is not None
            delta = means - ref_mean.unsqueeze(0)
            centered_full_cov.sub_(nk_safe.view(k, 1, 1) * (delta.unsqueeze(2) * delta.unsqueeze(1)))

    priors = nk_safe / nk_safe.sum()
    covars = _finalize_covariances(
        covariance_type,
        reg,
        nk_safe,
        means,
        sum_x2=sum_x2,
        xtx=xtx,
        n_total=n_total,
        centered_full_cov=centered_full_cov,
    )
    precisions_cholesky = cholesky_precision(covars, covariance_type)  # type: ignore[arg-type]
    return priors, means, precisions_cholesky


@torch.no_grad()
def fit_gmm(
    prepared: PreparedData,
    *,
    num_components: int,
    covariance_type: str,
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
    """Fit a :class:`GaussianMixtureModel` using the unified pure-PyTorch single-pass EM engine."""
    coll = collective or Collective.single()
    device = prepared.device
    dtype = prepared.dtype
    n_local = prepared.n_samples
    d = prepared.n_features
    k = num_components
    chunk_size = batch_size if (batch_size is not None and batch_size > 0) else n_local
    full_batch = (not coll.is_distributed) and prepared.on_device and chunk_size >= n_local
    acc_dtype = torch.float64 if device.type != "mps" else dtype

    n_total_t = coll.all_reduce_sum(torch.tensor(float(n_local), device=device, dtype=acc_dtype))
    n_total = float(n_total_t.item())

    priors, means, precisions_cholesky = _init_gmm_params(
        prepared=prepared,
        k=k,
        covariance_type=covariance_type,
        init_strategy=init_strategy,
        init_means=init_means,
        reg=covariance_regularization,
        chunk_size=chunk_size,
        kmeans_max_epochs=kmeans_max_epochs,
        n_total=n_total,
        collective=coll,
    )

    x2_full = prepared.ensure_x2() if covariance_type in ("diag", "spherical") else None
    x_norm2_full = prepared.ensure_x_norm2(chunk_size) if covariance_type == "spherical" else None
    xtx = prepared.ensure_xtx(chunk_size, collective=coll) if covariance_type == "tied" else None
    x_mean = prepared.ensure_x_mean(chunk_size, collective=coll) if covariance_type == "full" else None

    prev_nll = float("inf")
    nll = float("inf")
    converged = False
    num_iter = 0

    pbar = make_progress_bar(max_epochs, desc="GaussianMixture", enabled=enable_progress_bar, collective=coll)
    try:
        for it in range(max_epochs):
            num_iter = it + 1
            log_priors = priors.clamp_min(1e-30).log()

            if full_batch:
                x_c = prepared.tensor
                log_prob_comp = _log_normal(x_c, x2_full, x_norm2_full, means, precisions_cholesky, covariance_type)
                log_resp = log_prob_comp + log_priors
                log_prob = torch.logsumexp(log_resp, dim=1, keepdim=True)
                nll = float((-log_prob.mean()).item())
                resp = (log_resp - log_prob).exp()

                nk = resp.sum(dim=0)
                nk_safe = nk.clamp_min(10.0 * torch.finfo(dtype).eps)
                priors = nk_safe / nk_safe.sum()
                means = resp.t().matmul(x_c) / nk_safe.unsqueeze(1)

                if covariance_type in ("diag", "spherical"):
                    x_sq = x2_full if x2_full is not None else x_c.square()
                    sum_x2 = resp.t().matmul(x_sq)
                    covars = _finalize_covariances(
                        covariance_type, covariance_regularization, nk_safe, means, sum_x2=sum_x2
                    )
                elif covariance_type == "tied":
                    covars = _finalize_covariances(
                        covariance_type, covariance_regularization, nk_safe, means, xtx=xtx, n_total=n_total
                    )
                else:  # full
                    assert x_mean is not None
                    centered_full_cov = torch.zeros((k, d, d), device=device, dtype=dtype)
                    xc = x_c - x_mean
                    buf = torch.empty_like(xc)
                    for i in range(k):
                        torch.mul(xc, resp[:, i : i + 1], out=buf)
                        centered_full_cov[i].addmm_(buf.t(), xc)
                    delta = means - x_mean.unsqueeze(0)
                    centered_full_cov.sub_(nk_safe.view(k, 1, 1) * (delta.unsqueeze(2) * delta.unsqueeze(1)))
                    covars = _finalize_covariances(
                        covariance_type,
                        covariance_regularization,
                        nk_safe,
                        means,
                        centered_full_cov=centered_full_cov,
                    )
            else:
                nk = torch.zeros(k, device=device, dtype=dtype)
                sum_x = torch.zeros((k, d), device=device, dtype=dtype)
                sum_x2 = (
                    torch.zeros((k, d), device=device, dtype=dtype)
                    if covariance_type in ("diag", "spherical")
                    else None
                )
                centered_full_cov = (
                    torch.zeros((k, d, d), device=device, dtype=dtype) if covariance_type == "full" else None
                )
                nll_sum = torch.zeros((), device=device, dtype=acc_dtype)
                old_means = means

                for start, end, x_c in prepared.iter_chunks(chunk_size):
                    x2_c = x2_full[start:end] if x2_full is not None else None
                    xn2_c = x_norm2_full[start:end] if x_norm2_full is not None else None
                    log_prob_comp = _log_normal(x_c, x2_c, xn2_c, old_means, precisions_cholesky, covariance_type)
                    log_resp = log_prob_comp + log_priors
                    log_prob = torch.logsumexp(log_resp, dim=1, keepdim=True)
                    nll_sum.add_((-log_prob).sum(dtype=acc_dtype))
                    resp = (log_resp - log_prob).exp()

                    nk.add_(resp.sum(dim=0))
                    sum_x.addmm_(resp.t(), x_c)
                    if covariance_type in ("diag", "spherical"):
                        assert sum_x2 is not None
                        x_sq = x2_c if x2_c is not None else x_c.square()
                        sum_x2.addmm_(resp.t(), x_sq)
                    elif covariance_type == "full":
                        assert centered_full_cov is not None and x_mean is not None
                        xc = x_c - x_mean
                        buf = torch.empty_like(xc)
                        for i in range(k):
                            torch.mul(xc, resp[:, i : i + 1], out=buf)
                            centered_full_cov[i].addmm_(buf.t(), xc)

                coll.all_reduce_sum(nk)
                coll.all_reduce_sum(sum_x)
                if sum_x2 is not None:
                    coll.all_reduce_sum(sum_x2)
                if centered_full_cov is not None:
                    coll.all_reduce_sum(centered_full_cov)
                coll.all_reduce_sum(nll_sum)

                nll = float((nll_sum / n_total).item())
                nk_safe = nk.clamp_min(10.0 * torch.finfo(dtype).eps)
                priors = nk_safe / nk_safe.sum()
                means = sum_x / nk_safe.unsqueeze(1)
                if covariance_type == "full":
                    assert centered_full_cov is not None and x_mean is not None
                    delta = means - x_mean.unsqueeze(0)
                    centered_full_cov.sub_(nk_safe.view(k, 1, 1) * (delta.unsqueeze(2) * delta.unsqueeze(1)))
                covars = _finalize_covariances(
                    covariance_type,
                    covariance_regularization,
                    nk_safe,
                    means,
                    sum_x2=sum_x2,
                    xtx=xtx,
                    n_total=n_total,
                    centered_full_cov=centered_full_cov,
                )

            precisions_cholesky = cholesky_precision(covars, covariance_type)  # type: ignore[arg-type]
            pbar.update(1, nll=nll)

            if convergence_tolerance > 0 and prev_nll - nll < convergence_tolerance:
                converged = True
                break
            prev_nll = nll
    finally:
        pbar.close()

    labels: torch.Tensor | None = None
    if return_labels and not coll.is_distributed:
        labels = predict_labels(prepared, priors, means, precisions_cholesky, covariance_type, chunk_size)

    config = GaussianMixtureModelConfig(
        num_components=k,
        num_features=d,
        covariance_type=covariance_type,  # type: ignore[arg-type]
    )
    with torch.random.fork_rng(devices=[]):
        model = GaussianMixtureModel(config)
    if dtype != model.means.dtype:
        model = model.to(dtype=dtype)
    model.component_probs.copy_(priors.to("cpu"))
    model.means.copy_(means.to("cpu"))
    model.precisions_cholesky.copy_(precisions_cholesky.to("cpu"))

    return model, converged, num_iter, nll, labels


@torch.no_grad()
def predict_labels(
    prepared: PreparedData,
    priors: torch.Tensor,
    means: torch.Tensor,
    precisions_cholesky: torch.Tensor,
    covariance_type: str,
    chunk_size: int,
) -> torch.Tensor:
    """Predict most likely component indices as a CPU ``torch.int64`` tensor."""
    n = prepared.n_samples
    log_priors = priors.clamp_min(1e-30).log()
    x2_full = prepared.x2 if covariance_type in ("diag", "spherical") else None
    x_norm2_full = prepared.x_norm2 if covariance_type == "spherical" else None

    if prepared.on_device and chunk_size >= n:
        log_prob_comp = _log_normal(prepared.tensor, x2_full, x_norm2_full, means, precisions_cholesky, covariance_type)
        return (log_prob_comp + log_priors).argmax(dim=1).cpu()

    out = torch.empty(n, dtype=torch.int64)
    for start, end, x_c in prepared.iter_chunks(chunk_size):
        x2_c = x2_full[start:end] if x2_full is not None else None
        xn2_c = x_norm2_full[start:end] if x_norm2_full is not None else None
        log_prob_comp = _log_normal(x_c, x2_c, xn2_c, means, precisions_cholesky, covariance_type)
        out[start:end] = (log_prob_comp + log_priors).argmax(dim=1).cpu()
    return out


@torch.no_grad()
def predict_proba_and_nll(
    prepared: PreparedData,
    model: GaussianMixtureModel,
    chunk_size: int,
    *,
    need_proba: bool = True,
    need_nll: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute assignment probabilities and/or per-sample NLL on ``prepared.device``."""
    device = prepared.device
    dtype = prepared.dtype
    n = prepared.n_samples
    k = model.config.num_components
    covariance_type = model.config.covariance_type

    priors = model.component_probs.to(device=device, dtype=dtype)
    means = model.means.to(device=device, dtype=dtype)
    precisions_cholesky = model.precisions_cholesky.to(device=device, dtype=dtype)
    log_priors = priors.clamp_min(1e-30).log()
    x2_full = prepared.x2 if covariance_type in ("diag", "spherical") else None
    x_norm2_full = prepared.x_norm2 if covariance_type == "spherical" else None

    probs_out = torch.empty((n, k), dtype=dtype) if need_proba else None
    nll_out = torch.empty(n, dtype=dtype) if need_nll else None

    for start, end, x_c in prepared.iter_chunks(chunk_size):
        x2_c = x2_full[start:end] if x2_full is not None else None
        xn2_c = x_norm2_full[start:end] if x_norm2_full is not None else None
        log_prob_comp = _log_normal(x_c, x2_c, xn2_c, means, precisions_cholesky, covariance_type)
        log_resp = log_prob_comp + log_priors
        log_prob = torch.logsumexp(log_resp, dim=1, keepdim=True)
        if probs_out is not None:
            probs_out[start:end] = (log_resp - log_prob).exp().cpu()
        if nll_out is not None:
            nll_out[start:end] = (-log_prob.squeeze(1)).cpu()

    return probs_out, nll_out


def estimate_gaussian_covariances(
    data: torch.Tensor,
    responsibilities: torch.Tensor,
    means: torch.Tensor,
    covariance_type: str,
    reg: float = 1e-6,
) -> torch.Tensor:
    """Compute component covariances from ``data``, ``responsibilities``, and ``means``."""
    k, d = means.shape
    device = data.device
    dtype = data.dtype
    nk = responsibilities.sum(dim=0)
    nk_safe = nk.clamp_min(10.0 * torch.finfo(dtype).eps)

    sum_x2: torch.Tensor | None = None
    xtx: torch.Tensor | None = None
    centered_full_cov: torch.Tensor | None = None

    if covariance_type in ("diag", "spherical"):
        sum_x2 = responsibilities.t().matmul(data.square())
    elif covariance_type == "tied":
        xtx = data.t().matmul(data)
    else:
        centered_full_cov = torch.empty((k, d, d), device=device, dtype=dtype)
        for i in range(k):
            diff = data - means[i]
            centered_full_cov[i] = (diff * responsibilities[:, i : i + 1]).t().matmul(diff)

    return _finalize_covariances(
        covariance_type,
        reg,
        nk_safe,
        means,
        sum_x2=sum_x2,
        xtx=xtx,
        n_total=float(data.size(0)),
        centered_full_cov=centered_full_cov,
    )
