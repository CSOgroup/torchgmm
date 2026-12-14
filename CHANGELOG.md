# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## [Unreleased]

### Added

- Unified pure-PyTorch engine for `GaussianMixture` and `KMeans` supporting CPU, single GPU, MPS, and distributed multi-device training via `torch.distributed` ([#28](https://github.com/CSOgroup/torchgmm/pull/28)).
- Direct hardware and execution keyword arguments on `GaussianMixture` and `KMeans` (`accelerator`, `devices`, `max_epochs`, `precision`, `strategy`, `enable_progress_bar`) alongside backwards-compatible `trainer_params` support.
- `torchgmm.base.data.PreparedData` for reusing device-resident data and cached statistics across repeated fits, and a fast `GaussianMixture.fit_predict` method.
- Support for Python 3.14 ([#24](https://github.com/CSOgroup/torchgmm/issues/24)).

### Changed

- **Breaking:** Removed `pytorch-lightning` and `torchmetrics` dependencies and deleted the `lightning_module` and `metrics` submodules (`torchgmm.utils.lightning_module`, `torchgmm.bayes.gmm.lightning_module`, `torchgmm.clustering.kmeans.lightning_module`).
- Single-pass mini-batch EM replaces the two-epoch mini-batch split, significantly reducing GPU runtime.
- `devices="auto"` now defaults to a single device unless running inside an externally initialized `torch.distributed` process group (`torchrun`).

### Fixed

- Numerical stability in float32 across `full`, `tied`, `diag`, and `spherical` covariance updates, empty-component handling, and offset K-Means distances.
- `init_strategy="kmeans++"` covariance initialization in `GaussianMixture`.
- Preserved `float64` buffer dtypes across `save()` / `load()` and `clone()`.
- Ensured `GaussianMixture.nll_` and `KMeans.inertia_` reflect the final fitted parameters.
- Import error on Python 3.14 caused by setting `__doc__` on `typing.Union` type aliases.
