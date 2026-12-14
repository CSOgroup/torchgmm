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
    assert PreparedData.from_array(prepared, torch.device("cuda:0"), torch.float32) is prepared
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
    cloned_model = gmm64.model_.clone()
    assert cloned_model.means.dtype == torch.float64
    torch.testing.assert_close(cloned_model.means, gmm64.model_.means, atol=0, rtol=0)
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
    assert prep.resolve_chunk_size(None, num_components=10000) < 1000
    prep.on_device = True
    assert prep.resolve_chunk_size(None, num_components=50000) < 1000
    assert prep.resolve_chunk_size(128) == 128


@pytest.mark.parametrize("covariance_type", ["diag", "spherical", "tied", "full"])
@pytest.mark.parametrize("batch_size", [None, 127])
def test_tight_components_match_float64(covariance_type, batch_size):
    generator = torch.Generator().manual_seed(17)
    centers = torch.tensor([[-100.0] * 3, [100.0] * 3])
    data = centers.repeat_interleave(500, dim=0) + 0.01 * torch.randn(1000, 3, generator=generator)
    params = {"covariance_type": covariance_type, "accelerator": "cpu", "init_means": centers, "batch_size": batch_size}
    model = GaussianMixture(2, **params).fit(data)
    reference = GaussianMixture(2, precision=64, **params).fit(data.double())
    assert model.nll_ == pytest.approx(reference.nll_, abs=1e-4)
    torch.testing.assert_close(model.model_.covariances.double(), reference.model_.covariances, rtol=1e-3, atol=1e-8)
    torch.testing.assert_close(model.score_samples(data), -model.model_(data)[1])
    assert torch.equal(model.predict(data), reference.predict(data.double()))


@pytest.mark.parametrize("precision", [32, 64])
def test_tied_kmeans_plus_plus_and_empty_components(precision):
    data = torch.arange(1.0, 11.0)[:, None]
    torch.manual_seed(2)
    gmm = GaussianMixture(
        2, accelerator="cpu", covariance_type="tied", init_strategy="kmeans++", precision=precision, max_epochs=0
    ).fit(data)
    centers = gmm.model_.means
    # Initialization assigns to the nearest center, before applying the estimated priors.
    nearest = (data - centers.t()).abs().argmin(dim=1)
    residuals = data - centers[nearest]
    assert gmm.model_.covariances.item() == pytest.approx(residuals.square().mean().item() + 1e-6)
    centers = torch.tensor([[5.0], [1e9]])
    empty = GaussianMixture(2, accelerator="cpu", covariance_type="tied", init_means=centers, precision=precision).fit(
        data
    )
    assert empty.model_.covariances.item() == pytest.approx(data.var(unbiased=False).item() + 1e-6)


@pytest.mark.parametrize("epochs", [0, 1, 3])
def test_final_nll_matches_fitted_parameters(epochs):
    data = torch.arange(1.0, 21.0)[:, None]
    estimator = GaussianMixture(2, accelerator="cpu", init_strategy="random", max_epochs=epochs, batch_size=7)
    labels = estimator.fit_predict(data)
    assert estimator.nll_ == pytest.approx(estimator.score(data), abs=1e-6)
    assert torch.equal(labels, estimator.predict(data))


def test_fit_predict_honors_overrides():
    class CustomMixture(GaussianMixture):
        def fit(self, data):
            self.received = data
            return super().fit(data)

        def predict(self, data):
            return super().predict(data) + 1

    data = torch.randn(100, 3)
    model = CustomMixture(1, accelerator="cpu")
    assert torch.all(model.fit_predict(data) == 1)
    assert model.received is data


def test_fit_predict_uses_single_pass_without_overrides(monkeypatch):
    data = torch.randn(100, 3)
    estimator = GaussianMixture(2, accelerator="cpu", max_epochs=3)

    def fail(*args, **kwargs):
        raise AssertionError("fit_predict should not call predict after fitting")

    monkeypatch.setattr(estimator, "predict", fail)
    labels = estimator.fit_predict(data)
    assert labels.shape == (100,)


def test_distant_initial_center_preserves_scatter():
    x = torch.tensor([[-1.0], [1.0]])
    model = (
        GaussianMixture(
            1,
            covariance_type="full",
            init_means=torch.tensor([[2.0**27]]),
            max_epochs=0,
            accelerator="cpu",
            batch_size=1,
        )
        .fit(x)
        .model_
    )
    assert model.means.item() == 0
    assert model.covariances.item() == pytest.approx(1 + 1e-6)


def test_predict_proba_override_controls_labels():
    class Reversed(GaussianMixture):
        def predict_proba(self, data):
            return super().predict_proba(data).flip(1)

    x = torch.tensor([[-2.0], [-1.0], [1.0], [2.0]])
    estimator = Reversed(2, init_means=x[[0, 3]], accelerator="cpu")
    labels = estimator.fit_predict(x)
    expected = estimator.predict_proba(x).argmax(1)
    assert torch.equal(labels, expected)
    assert torch.equal(estimator.predict(x), expected)


def test_streaming_score_and_feature_check():
    x = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    estimator = GaussianMixture(1, covariance_type="diag", batch_size=2, accelerator="cpu").fit(x)
    assert estimator.score(x) == pytest.approx(estimator.score_samples(x).mean().item())
    with pytest.raises(ValueError, match="feature count"):
        estimator.predict(x[:, :1])


@pytest.mark.parametrize("covariance_type", ["diag", "spherical"])
def test_precision_overflow_disables_expansion(covariance_type):
    from torchgmm.bayes.gmm.engine import _can_expand

    shape = (1, 1) if covariance_type == "diag" else (1,)
    assert not _can_expand(torch.zeros(1, 1), torch.full(shape, 1e20), covariance_type)


def test_overflowing_initial_reference_stays_finite():
    x = torch.tensor([[1e308], [1e308]], dtype=torch.float64)
    model = (
        GaussianMixture(
            1,
            init_means=torch.tensor([[1e308]], dtype=torch.float64),
            max_epochs=0,
            precision=64,
            accelerator="cpu",
            batch_size=1,
        )
        .fit(x)
        .model_
    )
    assert torch.isfinite(model.means).all()
    assert torch.isfinite(model.covariances).all()


def test_load_without_attributes_file_warns(tmp_path):
    estimator = GaussianMixture(1, accelerator="cpu", max_epochs=2).fit(torch.randn(20, 2))
    estimator.save(tmp_path)
    (tmp_path / "attributes.json").unlink()
    with pytest.warns(UserWarning, match="Failed to read fitted attributes"):
        GaussianMixture.load(tmp_path)
