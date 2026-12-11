from __future__ import annotations

import torch

from torchgmm.base._fast import PreparedData

from .model import KMeansModel, KMeansModelConfig


@torch.no_grad()
def kmeans_random_init_fast(prepared: PreparedData, k: int) -> torch.Tensor:
    """Initialize K-Means centroids by sampling ``k`` random datapoints."""
    n = prepared.n_samples
    if k <= n:
        indices = torch.randperm(n)[:k]
    else:
        indices = torch.randint(0, n, (k,))
    return prepared.tensor[indices].to(device=prepared.device, dtype=prepared.dtype).clone()


@torch.no_grad()
def kmeans_plus_plus_init_fast(
    prepared: PreparedData,
    k: int,
    chunk_size: int,
) -> torch.Tensor:
    """Initialize K-Means centroids using exact K-Means++ on ``prepared.device``."""
    device = prepared.device
    dtype = prepared.dtype
    n = prepared.n_samples
    d = prepared.n_features
    centroids = torch.empty((k, d), device=device, dtype=dtype)

    idx0 = int(torch.randint(0, n, (1,)).item())
    centroids[0] = prepared.tensor[idx0].to(device)
    if k == 1:
        return centroids

    x_norm2 = prepared.ensure_x_norm2(chunk_size)
    min_dist2 = torch.full((n,), float("inf"), device=device, dtype=dtype)

    def _update_min_dist2(centroid: torch.Tensor) -> None:
        c_norm2 = (centroid * centroid).sum()
        if prepared.on_device and chunk_size >= n:
            d2 = (x_norm2 + c_norm2 - 2.0 * (prepared.tensor @ centroid)).clamp_min_(0.0)
            torch.minimum(min_dist2, d2, out=min_dist2)
        else:
            for start, end, x_c in prepared.iter_chunks(chunk_size):
                d2 = (x_norm2[start:end] + c_norm2 - 2.0 * (x_c @ centroid)).clamp_min_(0.0)
                torch.minimum(min_dist2[start:end], d2, out=min_dist2[start:end])

    _update_min_dist2(centroids[0])

    cdf_dtype = torch.float64 if device.type != "mps" else dtype
    for c in range(1, k):
        cdf = torch.cumsum(min_dist2.to(cdf_dtype), dim=0)
        total = cdf[-1]
        if total <= 0 or not torch.isfinite(total):
            idx = int(torch.randint(0, n, (1,)).item())
        else:
            u = torch.rand(1, device=device, dtype=cdf_dtype) * total
            idx = int(torch.searchsorted(cdf, u).clamp_max(n - 1).item())
        centroids[c] = prepared.tensor[idx].to(device)
        if c + 1 < k:
            _update_min_dist2(centroids[c])

    return centroids


@torch.no_grad()
def kmeans_lloyd_fast(
    prepared: PreparedData,
    centroids: torch.Tensor,
    chunk_size: int,
    max_epochs: int,
    convergence_tolerance: float = 1e-4,
) -> tuple[torch.Tensor, int, bool, float]:
    """Run Lloyd's algorithm on ``prepared`` and return ``(centroids, num_iter, converged, inertia)``."""
    k = centroids.shape[0]
    device = prepared.device
    dtype = prepared.dtype
    n = prepared.n_samples
    if max_epochs <= 0:
        return centroids, 0, False, float("nan")

    tol = convergence_tolerance * prepared.ensure_feature_var_mean(chunk_size) if convergence_tolerance != 0 else 0.0
    x_norm2 = prepared.ensure_x_norm2(chunk_size)
    acc_dtype = torch.float64 if device.type != "mps" else dtype

    num_iter = 0
    converged = False
    inertia = float("nan")

    for it in range(max_epochs):
        num_iter = it + 1
        c_norm2 = (centroids * centroids).sum(dim=1).unsqueeze(0)
        counts = torch.zeros(k, device=device, dtype=torch.int64)
        sums = torch.zeros_like(centroids)
        inertia_sum = torch.zeros((), device=device, dtype=acc_dtype)

        for start, end, x_c in prepared.iter_chunks(chunk_size):
            dists_shifted = c_norm2 - 2.0 * (x_c @ centroids.t())
            min_vals, assign = dists_shifted.min(dim=1)
            min_dist2 = (min_vals + x_norm2[start:end]).clamp_min_(0.0)
            inertia_sum.add_(min_dist2.sum(dtype=acc_dtype))
            counts.add_(torch.bincount(assign, minlength=k))
            sums.index_add_(0, assign, x_c)

        inertia = float((inertia_sum / float(n)).item())
        non_empty = counts > 0
        new_centroids = centroids.clone()
        if non_empty.any():
            new_centroids[non_empty] = sums[non_empty] / counts[non_empty].to(dtype).unsqueeze(1)

        shift = float(torch.linalg.norm(new_centroids - centroids).item())
        centroids = new_centroids
        if tol > 0 and shift < tol:
            converged = True
            break

    return centroids, num_iter, converged, inertia


@torch.no_grad()
def fit_kmeans_fast(
    prepared: PreparedData,
    *,
    num_clusters: int,
    init_strategy: str,
    convergence_tolerance: float,
    batch_size: int | None,
    max_epochs: int,
) -> tuple[KMeansModel, bool, int, float]:
    """Fit a :class:`KMeansModel` directly in PyTorch on a single device."""
    chunk_size = batch_size if (batch_size is not None and batch_size > 0) else prepared.n_samples

    if init_strategy == "random":
        centroids = kmeans_random_init_fast(prepared, num_clusters)
    else:
        centroids = kmeans_plus_plus_init_fast(prepared, num_clusters, chunk_size)

    centroids, num_iter, converged, inertia = kmeans_lloyd_fast(
        prepared=prepared,
        centroids=centroids,
        chunk_size=chunk_size,
        max_epochs=max_epochs,
        convergence_tolerance=convergence_tolerance,
    )

    config = KMeansModelConfig(num_clusters=num_clusters, num_features=prepared.n_features)
    with torch.random.fork_rng(devices=[]):
        model = KMeansModel(config)
    if prepared.dtype != model.centroids.dtype:
        model = model.to(dtype=prepared.dtype)
    model.centroids.copy_(centroids.to("cpu"))
    return model, converged, num_iter, inertia


@torch.no_grad()
def predict_kmeans_fast(
    prepared: PreparedData,
    model: KMeansModel,
    chunk_size: int,
    target: str,
) -> torch.Tensor:
    """Compute ``assignments``, ``inertias``, or ``distances`` on ``prepared.device``."""
    device = prepared.device
    dtype = prepared.dtype
    n = prepared.n_samples
    centroids = model.centroids.to(device=device, dtype=dtype)
    k = centroids.shape[0]

    if target == "distances":
        out = torch.empty((n, k), dtype=dtype)
        for start, end, x_c in prepared.iter_chunks(chunk_size):
            out[start:end] = torch.cdist(x_c, centroids).cpu()
        return out

    c_norm2 = (centroids * centroids).sum(dim=1).unsqueeze(0)
    if target == "assignments":
        out = torch.empty(n, dtype=torch.int64)
        for start, end, x_c in prepared.iter_chunks(chunk_size):
            dists = c_norm2 - 2.0 * (x_c @ centroids.t())
            out[start:end] = dists.argmin(dim=1).cpu()
        return out

    # target == "inertias"
    x_norm2 = prepared.ensure_x_norm2(chunk_size)
    out = torch.empty(n, dtype=dtype)
    for start, end, x_c in prepared.iter_chunks(chunk_size):
        min_vals = (c_norm2 - 2.0 * (x_c @ centroids.t())).min(dim=1).values
        out[start:end] = (min_vals + x_norm2[start:end]).clamp_min_(0.0).cpu()
    return out
