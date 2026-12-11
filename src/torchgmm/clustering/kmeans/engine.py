from __future__ import annotations

import torch

from torchgmm.base.runtime import Collective, PreparedData, make_progress_bar

from .model import KMeansModel, KMeansModelConfig


def _sample_rank_and_broadcast(
    weights: torch.Tensor,
    collective: Collective,
    device: torch.device,
) -> int:
    """Sample a rank index on rank 0 proportionally to ``weights`` and broadcast it to all ranks."""
    if not collective.is_distributed:
        return 0
    if collective.rank == 0:
        total = weights.sum()
        if total <= 0 or not torch.isfinite(total):
            chosen = int(torch.randint(0, collective.world_size, (1,)).item())
        else:
            cdf = torch.cumsum(weights, dim=0)
            u = torch.rand(1, device=weights.device, dtype=weights.dtype) * cdf[-1]
            chosen = int(torch.searchsorted(cdf, u).clamp_max(collective.world_size - 1).item())
        rank_buf = torch.tensor([chosen], device=device, dtype=torch.int64)
    else:
        rank_buf = torch.empty(1, device=device, dtype=torch.int64)
    collective.broadcast(rank_buf, src=0)
    return int(rank_buf.item())


@torch.no_grad()
def kmeans_random_init(
    prepared: PreparedData,
    k: int,
    collective: Collective | None = None,
) -> torch.Tensor:
    """Initialize K-Means centroids by sampling ``k`` random datapoints globally across all ranks."""
    coll = collective or Collective.single()
    device = prepared.device
    dtype = prepared.dtype
    n_local = prepared.n_samples

    if not coll.is_distributed:
        indices = torch.randperm(n_local)[:k] if k <= n_local else torch.randint(0, n_local, (k,))
        return prepared.tensor[indices].to(device=device, dtype=dtype).clone()

    counts = coll.all_gather_scalars(torch.tensor(n_local, device=device, dtype=torch.int64))
    n_total = int(counts.sum().item())
    offsets = torch.cumsum(counts, dim=0)
    local_end = int(offsets[coll.rank].item())
    local_start = local_end - n_local

    if coll.rank == 0:
        global_indices = (
            torch.randperm(n_total, device=device)[:k]
            if k <= n_total
            else torch.randint(0, n_total, (k,), device=device)
        )
    else:
        global_indices = torch.empty(k, device=device, dtype=torch.int64)
    coll.broadcast(global_indices, src=0)

    centroids = torch.zeros((k, prepared.n_features), device=device, dtype=dtype)
    mask = (global_indices >= local_start) & (global_indices < local_end)
    if mask.any():
        local_idx = (global_indices[mask] - local_start).cpu()
        centroids[mask] = prepared.tensor[local_idx].to(device=device, dtype=dtype)
    coll.all_reduce_sum(centroids)
    return centroids


@torch.no_grad()
def kmeans_plus_plus_init(
    prepared: PreparedData,
    k: int,
    chunk_size: int,
    collective: Collective | None = None,
) -> torch.Tensor:
    """Initialize K-Means centroids using exact K-Means++ across single or multiple ranks."""
    coll = collective or Collective.single()
    device = prepared.device
    dtype = prepared.dtype
    n_local = prepared.n_samples
    d = prepared.n_features
    centroids = torch.empty((k, d), device=device, dtype=dtype)
    cdf_dtype = torch.float64 if device.type != "mps" else dtype

    # Step 1: Pick the first centroid uniformly across all ranks (weighted by local shard size)
    rank_sizes = coll.all_gather_scalars(torch.tensor(float(n_local), device=device, dtype=cdf_dtype))
    src0 = _sample_rank_and_broadcast(rank_sizes, coll, device)
    centroid_buf = torch.empty(d, device=device, dtype=dtype)
    if coll.rank == src0:
        idx0 = int(torch.randint(0, n_local, (1,)).item())
        centroid_buf.copy_(prepared.tensor[idx0].to(device=device, dtype=dtype))
    coll.broadcast(centroid_buf, src=src0)
    centroids[0].copy_(centroid_buf)
    if k == 1:
        return centroids

    x_norm2 = prepared.ensure_x_norm2(chunk_size)
    min_dist2 = torch.full((n_local,), float("inf"), device=device, dtype=dtype)

    def _update_min_dist2(centroid: torch.Tensor) -> None:
        c_norm2 = (centroid * centroid).sum()
        if prepared.on_device and chunk_size >= n_local:
            d2 = (x_norm2 + c_norm2 - 2.0 * (prepared.tensor @ centroid)).clamp_min_(0.0)
            torch.minimum(min_dist2, d2, out=min_dist2)
        else:
            for start, end, x_c in prepared.iter_chunks(chunk_size):
                d2 = (x_norm2[start:end] + c_norm2 - 2.0 * (x_c @ centroid)).clamp_min_(0.0)
                torch.minimum(min_dist2[start:end], d2, out=min_dist2[start:end])

    _update_min_dist2(centroids[0])

    # Step 2: Sample remaining k - 1 centroids with probability proportional to squared distance
    for c in range(1, k):
        local_weight = min_dist2.sum(dtype=cdf_dtype)
        all_weights = coll.all_gather_scalars(local_weight)
        if all_weights.sum() <= 0 or not torch.isfinite(all_weights.sum()):
            src = _sample_rank_and_broadcast(rank_sizes, coll, device)
            if coll.rank == src:
                idx = int(torch.randint(0, n_local, (1,)).item())
                centroid_buf.copy_(prepared.tensor[idx].to(device=device, dtype=dtype))
        else:
            src = _sample_rank_and_broadcast(all_weights, coll, device)
            if coll.rank == src:
                cdf = torch.cumsum(min_dist2.to(cdf_dtype), dim=0)
                total = cdf[-1]
                if total <= 0 or not torch.isfinite(total):
                    idx = int(torch.randint(0, n_local, (1,)).item())
                else:
                    u = torch.rand(1, device=device, dtype=cdf_dtype) * total
                    idx = int(torch.searchsorted(cdf, u).clamp_max(n_local - 1).item())
                centroid_buf.copy_(prepared.tensor[idx].to(device=device, dtype=dtype))

        coll.broadcast(centroid_buf, src=src)
        centroids[c].copy_(centroid_buf)
        if c + 1 < k:
            _update_min_dist2(centroids[c])

    return centroids


@torch.no_grad()
def kmeans_lloyd(
    prepared: PreparedData,
    centroids: torch.Tensor,
    chunk_size: int,
    max_epochs: int,
    convergence_tolerance: float = 1e-4,
    collective: Collective | None = None,
    enable_progress_bar: bool = False,
) -> tuple[torch.Tensor, int, bool, float]:
    """Run Lloyd's algorithm across single or multiple ranks and return ``(centroids, num_iter, converged, inertia)``."""
    coll = collective or Collective.single()
    k = centroids.shape[0]
    device = prepared.device
    dtype = prepared.dtype
    if max_epochs <= 0:
        return centroids, 0, False, float("nan")

    tol = (
        convergence_tolerance * prepared.ensure_feature_var_mean(chunk_size, collective=coll)
        if convergence_tolerance != 0
        else 0.0
    )
    x_norm2 = prepared.ensure_x_norm2(chunk_size)
    acc_dtype = torch.float64 if device.type != "mps" else dtype
    n_total_t = coll.all_reduce_sum(torch.tensor(float(prepared.n_samples), device=device, dtype=acc_dtype))
    n_total = float(n_total_t.item())

    num_iter = 0
    converged = False
    inertia = float("nan")

    pbar = make_progress_bar(max_epochs, desc="KMeans", enabled=enable_progress_bar, collective=coll)
    try:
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

            coll.all_reduce_sum(counts)
            coll.all_reduce_sum(sums)
            coll.all_reduce_sum(inertia_sum)

            inertia = float((inertia_sum / n_total).item())
            non_empty = counts > 0
            new_centroids = centroids.clone()
            if non_empty.any():
                new_centroids[non_empty] = sums[non_empty] / counts[non_empty].to(dtype).unsqueeze(1)

            shift = float(torch.linalg.norm(new_centroids - centroids).item())
            centroids = new_centroids
            pbar.update(1, inertia=inertia)
            if tol > 0 and shift < tol:
                converged = True
                break
    finally:
        pbar.close()

    return centroids, num_iter, converged, inertia


@torch.no_grad()
def fit_kmeans(
    prepared: PreparedData,
    *,
    num_clusters: int,
    init_strategy: str,
    convergence_tolerance: float,
    batch_size: int | None,
    max_epochs: int,
    enable_progress_bar: bool = False,
    collective: Collective | None = None,
) -> tuple[KMeansModel, bool, int, float]:
    """Fit a :class:`KMeansModel` using the unified pure-PyTorch engine."""
    coll = collective or Collective.single()
    chunk_size = batch_size if (batch_size is not None and batch_size > 0) else prepared.n_samples

    if init_strategy == "random":
        centroids = kmeans_random_init(prepared, num_clusters, collective=coll)
    else:
        centroids = kmeans_plus_plus_init(prepared, num_clusters, chunk_size, collective=coll)

    centroids, num_iter, converged, inertia = kmeans_lloyd(
        prepared=prepared,
        centroids=centroids,
        chunk_size=chunk_size,
        max_epochs=max_epochs,
        convergence_tolerance=convergence_tolerance,
        collective=coll,
        enable_progress_bar=enable_progress_bar,
    )

    config = KMeansModelConfig(num_clusters=num_clusters, num_features=prepared.n_features)
    with torch.random.fork_rng(devices=[]):
        model = KMeansModel(config)
    if prepared.dtype != model.centroids.dtype:
        model = model.to(dtype=prepared.dtype)
    model.centroids.copy_(centroids.to("cpu"))
    return model, converged, num_iter, inertia


@torch.no_grad()
def predict_kmeans(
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
