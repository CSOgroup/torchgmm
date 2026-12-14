# pylint: disable=missing-function-docstring
import math

import pytest
import torch
from sklearn.cluster import KMeans as SklearnKMeans  # type: ignore
from tests._data.gmm import sample_gmm

from torchgmm.clustering import KMeans

torch.set_num_threads(15)


def test_fit_automatic_config():
    estimator = KMeans(4)
    data = torch.cat([torch.randn(1000, 3) * 0.1 - 100, torch.randn(1000, 3) * 0.1 + 100])
    estimator.fit(data)
    assert estimator.model_.config.num_clusters == 4
    assert estimator.model_.config.num_features == 3


def test_fit_num_iter():
    # The k-means++ iterations should find the centroids. Afterwards, it should only take a single
    # epoch until the centroids do not change anymore.
    data = torch.cat([torch.randn(1000, 4) * 0.1 - 100, torch.randn(1000, 4) * 0.1 + 100])

    estimator = KMeans(2)
    estimator.fit(data)

    assert estimator.num_iter_ == 1


@pytest.mark.flaky(max_runs=2, min_passes=1)
@pytest.mark.parametrize(
    ("num_epochs", "converged"),
    [(100, True), (1, False)],
)
def test_fit_converged(num_epochs: int, converged: bool):
    data, _ = sample_gmm(
        num_datapoints=10000,
        num_features=8,
        num_components=4,
        covariance_type="spherical",
    )

    estimator = KMeans(4, trainer_params={"max_epochs": num_epochs})
    estimator.fit(data)

    assert estimator.converged_ == converged


@pytest.mark.flaky(max_runs=5, min_passes=1)
@pytest.mark.parametrize(
    ("num_datapoints", "batch_size", "num_features", "num_centroids"),
    [
        (10000, None, 8, 4),
        (10000, 1000, 8, 4),
    ],
)
def test_fit_inertia(
    num_datapoints: int,
    batch_size: int | None,
    num_features: int,
    num_centroids: int,
):
    data, _ = sample_gmm(
        num_datapoints=num_datapoints,
        num_features=num_features,
        num_components=num_centroids,
        covariance_type="spherical",
    )

    # Ours
    estimator = KMeans(
        num_centroids,
        batch_size=batch_size,
    )
    ours_inertia = float("inf")
    for _ in range(10):
        ours_inertia = min(ours_inertia, estimator.fit(data).score(data))

    # Sklearn
    gmm = SklearnKMeans(num_centroids, n_init=10)
    sklearn_inertia = gmm.fit(data.numpy()).score(data.numpy())

    assert math.isclose(ours_inertia, -sklearn_inertia / data.size(0), rel_tol=0.01, abs_tol=0.01)


def test_identical_rows_converges_and_refit_resets_inertia(tmp_path):
    data = torch.ones((50, 3), dtype=torch.float32)
    km = KMeans(2, accelerator="cpu", max_epochs=10).fit(data)
    assert km.converged_
    assert km.num_iter_ == 1
    assert hasattr(km, "inertia_")

    # Refitting with max_epochs=0 must not leave stale inertia_
    km.set_params({"max_epochs": 0}).fit(data)
    assert "inertia_" not in km.__dict__
    km.save(tmp_path / "zero_epochs")
    reloaded = KMeans.load(tmp_path / "zero_epochs")
    assert torch.equal(reloaded.model_.centroids, km.model_.centroids)
    assert reloaded.num_iter_ == 0
    assert "inertia_" not in reloaded.__dict__

    # Float64 save/load preserves dtype
    data64 = torch.randn(100, 3, dtype=torch.float64)
    km64 = KMeans(2, accelerator="cpu", precision=64, max_epochs=10).fit(data64)
    km64.save(tmp_path)
    loaded = KMeans.load(tmp_path)
    assert loaded.model_.centroids.dtype == torch.float64


@pytest.mark.parametrize("batch_size", [None, 3])
def test_offset_distances_and_inertia(batch_size):
    data = torch.tensor([[10001.0], [10002.0], [10010.0], [10011.0]]).repeat(10, 1)
    torch.manual_seed(0)
    km = KMeans(2, accelerator="cpu", batch_size=batch_size).fit(data)
    assert km.score(data) == pytest.approx(0.25)
    assert km.inertia_ == pytest.approx(0.25)
    assert torch.all(km.transform(data).amin(dim=1) == 0.5)
    assert torch.equal(km.predict(data), km.model_(data)[1])


def test_lloyd_preserves_close_points_with_distant_outlier():
    x = torch.tensor([[-201326592.0], [0.0], [1.0]])
    estimator = KMeans(3, init_strategy="random", accelerator="cpu").fit(x)
    torch.testing.assert_close(estimator.model_.centroids.sort(dim=0).values, x)
    assert estimator.inertia_ == 0


def test_lloyd_expansion_guard():
    from torchgmm.clustering.kmeans.engine import _expansion_is_stable

    centroids = torch.tensor([[-1.0, 0.0], [1.0, 0.5], [0.0, 3.0]])
    assert _expansion_is_stable(centroids, centroids.mean(dim=0))
    spread = torch.tensor([[-201326592.0], [0.0], [1.0]])
    assert not _expansion_is_stable(spread, spread.mean(dim=0))
    # Distances that overflow cannot be compared after expansion.
    huge = torch.tensor([[0.0], [1.9e19], [3.8e19]])
    assert not _expansion_is_stable(huge, huge.mean(dim=0))
    # Coincident centroids are trivially separable.
    assert _expansion_is_stable(torch.zeros(3, 2), torch.zeros(2))


def test_lloyd_expansion_guard_blocks_match():
    from torchgmm.clustering.kmeans.engine import _expansion_is_stable

    torch.manual_seed(0)
    for centroids in (torch.randn(50, 3), torch.tensor([[0.0], [1.0], [1e5], [1e5 + 1e-2]])):
        origin = centroids.mean(dim=0)
        assert _expansion_is_stable(centroids, origin) == _expansion_is_stable(centroids, origin, block_size=7)


def test_lloyd_expansion_guard_accounts_for_tf32():
    from torchgmm.clustering.kmeans.engine import _expansion_is_stable

    centroids = torch.tensor([[0.0], [1.01], [90.0], [92.0], [94.0], [96.0], [98.0], [100.0]])
    origin = centroids.mean(dim=0)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        assert _expansion_is_stable(centroids, origin)
        torch.set_float32_matmul_precision("high")
        assert not _expansion_is_stable(centroids, origin)
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_lloyd_tf32_keeps_distinct_points():
    x = torch.zeros(8192, 64, device="cuda")
    x[:, 0] = torch.tensor([0.0, 1.01, 90.0, 92.0, 94.0, 96.0, 98.0, 100.0], device="cuda").repeat(1024)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        torch.manual_seed(42)
        estimator = KMeans(8, accelerator="cuda", max_epochs=25, enable_progress_bar=False).fit(x)
    finally:
        torch.set_float32_matmul_precision(previous)
    assert estimator.inertia_ == pytest.approx(0.0, abs=1e-6)
