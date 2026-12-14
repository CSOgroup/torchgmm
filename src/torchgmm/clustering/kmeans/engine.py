from __future__ import annotations

import torch

from torchgmm.base.data import PreparedData
from torchgmm.base.distributed import Collective
from torchgmm.base.runtime import make_progress_bar

from .model import KMeansModel, KMeansModelConfig, centroid_distances


def _matmul_eps(dtype: torch.dtype) -> float:
    """Relative rounding error of a matrix multiplication in ``dtype`` under current settings."""
    eps = torch.finfo(dtype).eps
    if dtype == torch.float32:
        # Reduced-precision float32 matmuls: TF32 keeps 10 mantissa bits, bfloat16 keeps 7.
        precision = torch.get_float32_matmul_precision()
        if precision == "medium":
            eps = max(eps, 2.0**-7)
        elif precision == "high":  # Also reported when ``torch.backends.cuda.matmul.allow_tf32`` is set.
            eps = max(eps, 2.0**-10)
    return eps


def _expansion_is_stable(centroids: torch.Tensor, origin: torch.Tensor, block_size: int = 2**22) -> bool:
    """Whether ``|x|^2 - 2 x.c + |c|^2`` on centered data can still separate the centroids.

    The expanded form costs one matrix multiplication per chunk but loses about
    ``eps * |c|^2`` to rounding, where ``eps`` reflects reduced-precision (e.g. TF32) matmuls.
    Compare that error with the smallest squared distance between distinct centroids and fall
    back to exact coordinate differences when they would be indistinguishable (e.g. widely
    spread data with closely spaced clusters) or when the distances are not finite.
    """
    k = centroids.shape[0]
    if k < 2:
        return True
    scale = (centroids - origin).square().sum(dim=1).amax()
    # Pairwise distances come from the original coordinates: centering itself can round
    # nearby centroids together. Rows are processed in blocks to bound the K x K workspace.
    min_sep = torch.full((), float("inf"), device=centroids.device, dtype=centroids.dtype)
    finite = torch.isfinite(scale)
    rows = max(1, block_size // k)
    for start in range(0, k, rows):
        block = torch.cdist(
            centroids[start : start + rows], centroids, compute_mode="donot_use_mm_for_euclid_dist"
        ).square()
        finite = finite & torch.isfinite(block).all()
        min_sep = torch.minimum(min_sep, torch.where(block > 0, block, min_sep).amin())
    if not bool(finite):
        return False
    if bool(torch.isinf(min_sep)):
        return True  # All centroids coincide.
    return bool(_matmul_eps(centroids.dtype) * scale <= 1e-3 * min_sep)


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

    min_dist2 = torch.full((n_local,), float("inf"), device=device, dtype=dtype)

    def _update_min_dist2(centroid: torch.Tensor) -> None:
        for start, end, x_c in prepared.iter_chunks(chunk_size):
            d2 = (x_c - centroid).square_().sum(dim=1)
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
) -> tuple[torch.Tensor, int, bool]:
    """Run Lloyd's algorithm across single or multiple ranks."""
    coll = collective or Collective.single()
    k = centroids.shape[0]
    device = prepared.device
    if max_epochs <= 0:
        return centroids, 0, False

    tol = (
        convergence_tolerance * prepared.ensure_feature_var_mean(chunk_size, collective=coll)
        if convergence_tolerance != 0
        else 0.0
    )
    origin = prepared.ensure_x_mean(chunk_size, coll)
    num_iter = 0
    converged = False

    pbar = make_progress_bar(max_epochs, desc="KMeans", enabled=enable_progress_bar, rank=coll.rank)
    try:
        for it in range(max_epochs):
            num_iter = it + 1
            counts = torch.zeros(k, device=device, dtype=torch.int64)
            sums = torch.zeros_like(centroids)
            # Center before expanding distances so translating the dataset does not erase the
            # differences between centroids. The row norm cancels in argmin.
            centers = centroids - origin
            expand = _expansion_is_stable(centroids, origin)
            norm2 = centers.square().sum(dim=1)

            for _, _, x_c in prepared.iter_chunks(chunk_size):
                if expand:
                    assign = torch.addmm(norm2, x_c - origin, centers.t(), alpha=-2).argmin(dim=1)
                else:
                    assign = centroid_distances(x_c, centroids).argmin(dim=1)
                residual = x_c - centroids.index_select(0, assign)
                counts.add_(torch.bincount(assign, minlength=k))
                sums.index_add_(0, assign, residual)

            coll.all_reduce_sum(counts)
            coll.all_reduce_sum(sums)
            new_centroids = centroids + sums / counts.clamp_min(1).unsqueeze(1)

            shift = float(torch.linalg.norm(new_centroids - centroids).item())
            centroids = new_centroids
            pbar.update(1, shift=shift)
            if convergence_tolerance > 0 and shift <= tol:
                converged = True
                break
    finally:
        pbar.close()

    return centroids, num_iter, converged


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
    chunk_size = prepared.resolve_chunk_size(batch_size, num_clusters)

    if init_strategy == "random":
        centroids = kmeans_random_init(prepared, num_clusters, collective=coll)
    else:
        centroids = kmeans_plus_plus_init(prepared, num_clusters, chunk_size, collective=coll)

    centroids, num_iter, converged = kmeans_lloyd(
        prepared=prepared,
        centroids=centroids,
        chunk_size=chunk_size,
        max_epochs=max_epochs,
        convergence_tolerance=convergence_tolerance,
        collective=coll,
        enable_progress_bar=enable_progress_bar,
    )

    # GMM initialization only needs the centers. Compute standalone inertia on
    # the final centers, once, including contributions from uneven shards.
    inertia = float("nan")
    if num_iter:
        acc_dtype = torch.float64 if prepared.device.type != "mps" else prepared.dtype
        total = torch.zeros((), device=prepared.device, dtype=acc_dtype)
        for _, _, x in prepared.iter_chunks(chunk_size):
            distances = centroid_distances(x, centroids)
            total.add_(distances.amin(dim=1).square().sum(dtype=acc_dtype))
        count = torch.tensor(prepared.n_samples, device=prepared.device, dtype=acc_dtype)
        inertia = float((coll.all_reduce_sum(total) / coll.all_reduce_sum(count)).item())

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

    shape = (n, k) if target == "distances" else (n,)
    out = torch.empty(shape, dtype=torch.int64 if target == "assignments" else dtype)
    for start, end, x_c in prepared.iter_chunks(chunk_size):
        distances = centroid_distances(x_c, centroids)
        if target == "assignments":
            out[start:end] = distances.argmin(dim=1).cpu()
        elif target == "inertias":
            out[start:end] = distances.amin(dim=1).square().cpu()
        else:
            out[start:end] = distances.cpu()
    return out
