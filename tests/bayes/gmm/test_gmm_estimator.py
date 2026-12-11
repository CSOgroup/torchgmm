# pylint: disable=missing-function-docstring
import math

import pytest
import torch
from sklearn.mixture import GaussianMixture as SklearnGaussianMixture  # type: ignore
from tests._data.gmm import sample_gmm
from torch.utils.data import TensorDataset

from torchgmm.base.data import PreparedData
from torchgmm.bayes import GaussianMixture
from torchgmm.bayes.core import CovarianceType

torch.set_num_threads(15)


def test_fit_model_config():
    estimator = GaussianMixture()
    data = torch.randn(1000, 4)
    estimator.fit(data)

    assert estimator.model_.config.num_components == 1
    assert estimator.model_.config.num_features == 4


@pytest.mark.parametrize("batch_size", [2, None])
def test_fit_num_iter(batch_size: int | None):
    # For the following data, K-means will find centroids [0.5, 3.5]. The estimator first computes
    # the NLL (first iteration), afterwards there is no improvmement in the NLL (second iteration).
    data = torch.as_tensor([[0.0], [1.0], [3.0], [4.0]])
    estimator = GaussianMixture(
        2,
        batch_size=batch_size,
    )
    estimator.fit(data)

    assert estimator.num_iter_ == 2


@pytest.mark.flaky(max_runs=3, min_passes=1)
@pytest.mark.parametrize(
    ("batch_size", "max_epochs", "converged"),
    [(2, 1, False), (2, 3, True), (None, 1, False), (None, 3, True)],
)
def test_fit_converged(batch_size: int | None, max_epochs: int, converged: bool):
    data = torch.as_tensor([[0.0], [1.0], [3.0], [4.0]])

    estimator = GaussianMixture(
        2,
        batch_size=batch_size,
        trainer_params={"max_epochs": max_epochs},
    )
    estimator.fit(data)
    assert estimator.converged_ == converged


@pytest.mark.flaky(max_runs=25, min_passes=1)
@pytest.mark.parametrize(
    ("num_datapoints", "batch_size", "num_features", "num_components", "covariance_type"),
    [
        (10000, 10000, 4, 4, "spherical"),
        (10000, 10000, 4, 4, "diag"),
        (10000, 10000, 4, 4, "tied"),
        (10000, 10000, 4, 4, "full"),
        (10000, 1000, 4, 4, "spherical"),
        (10000, 1000, 4, 4, "diag"),
        (10000, 1000, 4, 4, "tied"),
        (10000, 1000, 4, 4, "full"),
    ],
)
def test_fit_nll(
    num_datapoints: int,
    batch_size: int,
    num_features: int,
    num_components: int,
    covariance_type: CovarianceType,
):
    data, _ = sample_gmm(
        num_datapoints=num_datapoints,
        num_features=num_features,
        num_components=num_components,
        covariance_type=covariance_type,
    )

    # Ours
    estimator = GaussianMixture(
        num_components,
        covariance_type=covariance_type,
        batch_size=batch_size,
    )
    ours_nll = estimator.fit(data).score(data)

    # Sklearn
    gmm = SklearnGaussianMixture(num_components, covariance_type=covariance_type)
    sklearn_nll = gmm.fit(data.numpy()).score(data.numpy())

    assert math.isclose(ours_nll, -sklearn_nll, rel_tol=0.01, abs_tol=0.01)


@pytest.mark.parametrize("covariance_type", ["spherical", "diag", "tied", "full"])
def test_chunked_matches_full_batch(covariance_type: CovarianceType):
    torch.manual_seed(0)
    data, _ = sample_gmm(num_datapoints=1200, num_features=6, num_components=4, covariance_type=covariance_type)
    init_means = data[:4].clone()

    full = GaussianMixture(
        4,
        covariance_type=covariance_type,
        init_means=init_means,
        batch_size=None,
        accelerator="cpu",
        max_epochs=15,
    ).fit(data)
    chunked = GaussianMixture(
        4,
        covariance_type=covariance_type,
        init_means=init_means,
        batch_size=256,
        accelerator="cpu",
        max_epochs=15,
    ).fit(data)

    assert math.isclose(full.nll_, chunked.nll_, rel_tol=1e-4, abs_tol=1e-4)
    assert torch.equal(full.predict(data), chunked.predict(data))


@pytest.mark.parametrize("init_strategy", ["kmeans", "kmeans++", "random"])
def test_init_strategies(init_strategy: str):
    torch.manual_seed(0)
    data, _ = sample_gmm(num_datapoints=800, num_features=5, num_components=4, covariance_type="diag")
    estimator = GaussianMixture(
        4,
        covariance_type="diag",
        init_strategy=init_strategy,  # type: ignore[arg-type]
        accelerator="cpu",
        max_epochs=15,
    ).fit(data)
    assert math.isfinite(estimator.nll_)
    assert estimator.predict(data).shape == (len(data),)


def test_prepared_data_dataset_and_save_load(tmp_path):
    torch.manual_seed(0)
    data, _ = sample_gmm(num_datapoints=800, num_features=5, num_components=4, covariance_type="full")
    prepared = PreparedData.from_array(data, torch.device("cpu"), torch.float32)

    estimator = GaussianMixture(
        4,
        covariance_type="full",
        accelerator="cpu",
        max_epochs=15,
        enable_progress_bar=False,
    )
    labels = estimator.fit_predict(prepared)
    assert torch.equal(labels, estimator.predict(prepared))
    assert torch.equal(labels, estimator.predict(data))
    assert torch.equal(labels, estimator.predict(TensorDataset(data)))

    estimator.save(tmp_path)
    loaded = GaussianMixture.load(tmp_path)
    assert torch.equal(loaded.predict(data), labels)
    assert math.isclose(loaded.nll_, estimator.nll_)


def test_float64_precision_check():
    data = torch.randn(200, 4, dtype=torch.float64)
    with pytest.raises(ValueError, match="float64"):
        GaussianMixture(3, accelerator="cpu").fit(data)
    estimator = GaussianMixture(3, accelerator="cpu", precision=64, max_epochs=10).fit(data)
    assert math.isfinite(estimator.nll_)
    assert estimator.predict(data).shape == (len(data),)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("covariance_type", ["spherical", "diag", "tied", "full"])
def test_gpu_fit_predict(covariance_type: CovarianceType):
    torch.manual_seed(0)
    data, _ = sample_gmm(num_datapoints=1200, num_features=6, num_components=4, covariance_type=covariance_type)
    prepared = PreparedData.from_array(data, torch.device("cuda"), torch.float32)
    estimator = GaussianMixture(
        4,
        covariance_type=covariance_type,
        batch_size=400,
        accelerator="gpu",
        devices=1,
        max_epochs=15,
    )
    labels = estimator.fit_predict(prepared)
    assert math.isfinite(estimator.nll_)
    assert estimator.model_.means.device.type == "cpu"
    assert torch.equal(labels, estimator.predict(prepared))


def test_full_covariance_numerical_stability_and_empty_component():
    # Regression test: clusters far from global mean with tiny spread must not fail Cholesky
    torch.manual_seed(0)
    c1 = torch.randn(500, 3) * 0.01 - 100.0
    c2 = torch.randn(500, 3) * 0.01 + 100.0
    data = torch.cat([c1, c2], dim=0)
    for batch_size in (None, 256):
        gmm = GaussianMixture(
            2,
            covariance_type="full",
            batch_size=batch_size,
            accelerator="cpu",
            max_epochs=25,
        ).fit(data)
        assert math.isfinite(gmm.nll_)

    # Regression test: empty initial component must not produce an indefinite covariance
    small = torch.tensor([[10.0], [11.0], [12.0]])
    init_means = torch.tensor([[10.0], [100.0]])
    gmm_empty = GaussianMixture(
        2,
        covariance_type="full",
        init_means=init_means,
        accelerator="cpu",
        max_epochs=10,
    ).fit(small)
    assert math.isfinite(gmm_empty.nll_)


def test_clone_and_float64_save_load(tmp_path):
    gmm = GaussianMixture(3, accelerator="cpu")
    assert gmm._kmeans_max_epochs() == 300
    cloned = gmm.clone()
    assert cloned._kmeans_max_epochs() == 300
    assert cloned.trainer_params is None

    data64 = torch.randn(200, 4, dtype=torch.float64)
    gmm64 = GaussianMixture(3, accelerator="cpu", precision=64, max_epochs=10).fit(data64)
    gmm64.save(tmp_path)
    loaded = GaussianMixture.load(tmp_path)
    assert loaded.model_.means.dtype == torch.float64
    assert torch.equal(loaded.predict(data64), gmm64.predict(data64))


def test_unsupported_trainer_params_warns():
    data = torch.randn(100, 3)
    with pytest.warns(UserWarning, match="num_nodes"):
        GaussianMixture(2, trainer_params={"accelerator": "cpu", "num_nodes": 2, "max_epochs": 3}).fit(data)


def test_nonresident_auto_chunk_size():
    data = torch.randn(1000, 4)
    prep = PreparedData(
        tensor=data,
        device=torch.device("cpu"),
        dtype=torch.float32,
        on_device=False,
        n_samples=1000,
        n_features=4,
    )
    # Must bound chunk size when on_device=False and batch_size=None
    assert prep.resolve_chunk_size(None) <= 1000
    assert prep.resolve_chunk_size(128) == 128
