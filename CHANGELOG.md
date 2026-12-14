# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## [Unreleased]

## [0.2.0] - 2026-12-14

### Added

- Unified pure-PyTorch engine for `GaussianMixture` and `KMeans` supporting CPU, single GPU, MPS, and distributed multi-device training via `torch.distributed` ([#28](https://github.com/CSOgroup/torchgmm/pull/28)).
- Direct hardware and execution keyword arguments on `GaussianMixture` and `KMeans` (`accelerator`, `devices`, `max_epochs`, `precision`, `strategy`, `enable_progress_bar`) alongside backwards-compatible `trainer_params` support.
- `torchgmm.base.data.PreparedData` for reusing device-resident data and cached statistics across repeated fits, and a fast `GaussianMixture.fit_predict` method.
- Support for Python 3.14 ([#24](https://github.com/CSOgroup/torchgmm/issues/24)).
- `copy` keyword argument on `PreparedData.from_array` ([#29](https://github.com/CSOgroup/torchgmm/pull/29)).

### Changed

- **Breaking:** Removed `pytorch-lightning` and `torchmetrics` dependencies and deleted the `lightning_module` and `metrics` submodules (`torchgmm.utils.lightning_module`, `torchgmm.bayes.gmm.lightning_module`, `torchgmm.clustering.kmeans.lightning_module`).
- Single-pass mini-batch EM replaces the two-epoch mini-batch split, significantly reducing GPU runtime.
- `PreparedData.from_array` now copies inputs that would share memory with the caller's array by default, so in-place changes to the source no longer affect prepared data or its cached statistics. Pass `copy=False` to avoid the extra memory ([#29](https://github.com/CSOgroup/torchgmm/pull/29)).
- `GaussianMixture.predict` and `fit_predict` use a subclass's `predict_proba` override when one is defined ([#29](https://github.com/CSOgroup/torchgmm/pull/29)).
- `GaussianMixture.score` reduces the negative log-likelihood while streaming instead of materializing per-sample values ([#29](https://github.com/CSOgroup/torchgmm/pull/29)).
- `devices="auto"` now defaults to a single device unless running inside an externally initialized `torch.distributed` process group (`torchrun`).

### Fixed

- Numerical stability in float32 across `full`, `tied`, `diag`, and `spherical` covariance updates, empty-component handling, and offset K-Means distances.
- `init_strategy="kmeans++"` covariance initialization in `GaussianMixture`.
- Preserved `float64` buffer dtypes across `save()` / `load()` and `clone()`.
- Ensured `GaussianMixture.nll_` and `KMeans.inertia_` reflect the final fitted parameters.
- Loading estimators saved with only a model checkpoint and no scalar attributes file ([#29](https://github.com/CSOgroup/torchgmm/pull/29)).
- Restoring models whose buffers have mixed dtypes ([#29](https://github.com/CSOgroup/torchgmm/pull/29)).
- Distributed runs no longer reuse feature statistics cached on a `PreparedData` from a different process group or shard ([#29](https://github.com/CSOgroup/torchgmm/pull/29)).
- Overflow of squared precisions in `diag` and `spherical` log-likelihoods, and float32 precision of K-Means assignments ([#29](https://github.com/CSOgroup/torchgmm/pull/29)).
- Automatic chunk sizing now budgets for the per-component projection used by `full` covariance, avoiding out-of-memory errors with many components ([#29](https://github.com/CSOgroup/torchgmm/pull/29)).
- Validation of the feature count at prediction time ([#29](https://github.com/CSOgroup/torchgmm/pull/29)).
- Covariance initialization from user-supplied `init_means` far from the data ([#29](https://github.com/CSOgroup/torchgmm/pull/29)).
- Import error on Python 3.14 caused by setting `__doc__` on `typing.Union` type aliases.
