# pylint: disable=protected-access,missing-function-docstring
from collections.abc import Callable
from typing import Any

import numpy as np
import sklearn.mixture._gaussian_mixture as skgmm  # type: ignore
import torch

from torchgmm.bayes.core import CovarianceType
from torchgmm.bayes.gmm.engine import estimate_gaussian_covariances


def test_covariance_spherical():
    _test_covariance("spherical", skgmm._estimate_gaussian_covariances_spherical)  # type: ignore


def test_covariance_diag():
    _test_covariance("diag", skgmm._estimate_gaussian_covariances_diag)  # type: ignore


def test_covariance_tied():
    _test_covariance("tied", skgmm._estimate_gaussian_covariances_tied)  # type: ignore


def test_covariance_full():
    _test_covariance("full", skgmm._estimate_gaussian_covariances_full)  # type: ignore


def _test_covariance(
    covariance_type: CovarianceType,
    sk_aggregator: Callable[[Any, Any, Any, Any, Any], Any],
):
    reg = 1e-5
    data1 = torch.tensor([[5.0, 2.0], [3.0, 4.0], [1.0, 0.0]])
    responsibilities1 = torch.tensor([[0.3, 0.3, 0.4], [0.8, 0.1, 0.1], [0.4, 0.5, 0.1]])

    # sklearn's moment identities assume that each mean is the weighted sample mean.
    means = (responsibilities1.t() @ data1) / responsibilities1.sum(0)[:, None]
    actual = estimate_gaussian_covariances(data1, responsibilities1, means, covariance_type, reg=reg)
    expected = sk_aggregator(  # type: ignore
        responsibilities1.numpy(),
        data1.numpy(),
        responsibilities1.sum(0).numpy(),
        means.numpy(),
        reg,
    ).astype(np.float32)
    assert torch.allclose(actual, torch.from_numpy(expected), atol=1e-5)

    data2 = torch.tensor([[8.0, 2.5], [1.5, 4.0]])
    responsibilities2 = torch.tensor([[0.7, 0.2, 0.1], [0.5, 0.4, 0.1]])
    data = torch.cat([data1, data2])
    responsibilities = torch.cat([responsibilities1, responsibilities2])
    means = (responsibilities.t() @ data) / responsibilities.sum(0)[:, None]
    actual = estimate_gaussian_covariances(data, responsibilities, means, covariance_type, reg=reg)
    expected = sk_aggregator(  # type: ignore
        responsibilities.numpy(),
        data.numpy(),
        responsibilities.sum(0).numpy(),
        means.numpy(),
        reg,
    ).astype(np.float32)
    assert torch.allclose(actual, torch.from_numpy(expected), atol=1e-5)


def test_tied_covariance_about_non_average_centers():
    data = torch.arange(1.0, 11.0)[:, None]
    labels = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    responsibilities = torch.nn.functional.one_hot(labels, num_classes=3).float()
    centers = torch.tensor([[1.0], [10.0], [1e6]])
    actual = estimate_gaussian_covariances(data, responsibilities, centers, "tied", reg=0)
    expected = (data - centers[labels]).square().mean()
    torch.testing.assert_close(actual.squeeze(), expected)
