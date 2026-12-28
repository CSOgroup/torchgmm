# TorchGMM

[![Tests][badge-tests]][link-tests]
[![Documentation][badge-docs]][link-docs]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/CSOgroup/torchgmm/test.yaml?branch=main
[link-tests]: https://github.com/CSOgroup/torchgmm/actions/workflows/test.yml
[badge-docs]: https://img.shields.io/readthedocs/torchgmm
[link-docs]: https://torchgmm.readthedocs.io/

TorchGMM allows to run Gaussian Mixture Models on single or multiple CPUs/GPUs.
The repository is a fork from [PyCave](https://github.com/borchero/pycave) and [LightKit](https://github.com/borchero/lightkit), two amazing packages developed by [Oliver Borchert](https://github.com/borchero) that are not being maintained anymore.
While PyCave implements additional models such as Markov Chains, TorchGMM focuses only on Gaussian Mixture Models.

The models are implemented directly in [PyTorch](https://pytorch.org/), and provide an `Estimator` API
that is compatible with [scikit-learn](https://scikit-learn.org/stable/).

For Gaussian mixture models, TorchGMM runs directly on CPU, GPU, MPS, or distributed workers and
enables training on large datasets via single-pass mini-batch EM. See the
[benchmark documentation](https://torchgmm.readthedocs.io/en/latest/benchmark.html) for details.

## Features

- Support for CPU, GPU, MPS, and distributed multi-GPU / multi-node training directly in PyTorch
- Single-pass mini-batch EM and K-Means for large datasets
- Well-structured implementation of models
    - High-level `Estimator` API allows for easy usage such that models feel and behave like in
      scikit-learn
    - Low-level PyTorch `Module` manages the model parameters

## Getting started

Please refer to the [documentation](https://torchgmm.readthedocs.io/), in particular the
[API reference](https://torchgmm.readthedocs.io/en/latest/api.html).

### Requirements

TorchGMM requires PyTorch to be installed. The installation instructions can be found on the
[PyTorch website](https://pytorch.org/get-started/locally/).

TorchGMM is available via `pip`:

```bash
pip install torchgmm
```

## Usage

If you've ever used scikit-learn, you'll feel right at home when using TorchGMM. First, let's create
some artificial data to work with:

```python
import torch

X = torch.cat([
    torch.randn(10000, 8) - 5,
    torch.randn(10000, 8),
    torch.randn(10000, 8) + 5,
])
```

This dataset consists of three clusters with 8-dimensional datapoints. If you want to fit a K-Means
model, to find the clusters' centroids, it's as easy as:

```python
from torchgmm.clustering import KMeans

estimator = KMeans(3)
estimator.fit(X)

# Once the estimator is fitted, it provides various properties. One of them is
# the `model_` property which yields the PyTorch module with the fitted parameters.
print("Centroids are:")
print(estimator.model_.centroids)
```

Due to the high-level estimator API, the usage for all machine learning models is similar. The API
documentation provides more detailed information about parameters that can be passed to estimators
and which methods are available.

### Reusing Prepared Data Across Multiple Fits

When fitting many models on the same dataset (e.g. searching over the number of clusters `K` or
multiple random restarts), prepare the input once with `PreparedData` and call `fit_predict` to
avoid repeated CPU-to-GPU transfers:

```python
import torch
from torchgmm.base.data import PreparedData
from torchgmm.bayes import GaussianMixture

X_prepared = PreparedData.from_array(X, torch.device("cuda:0"), torch.float32)

for k in range(2, 10):
    gmm = GaussianMixture(k, covariance_type="full", accelerator="gpu", max_epochs=50)
    labels = gmm.fit_predict(X_prepared)
```

### GPU and Distributed Training

Hardware and execution options can be passed directly to the estimator initializer (legacy `trainer_params`
dictionaries are also accepted for backwards compatibility):

```python
# Single GPU
estimator = KMeans(3, accelerator="gpu", devices=1)

# Multiple local GPUs (via torch.multiprocessing + torch.distributed; wrap scripts in `if __name__ == "__main__":`)
estimator = KMeans(3, accelerator="gpu", devices=2)
```

With `torchrun`, initialize the process group in your training script. Each process should
load the same full input. TorchGMM partitions the rows across ranks during fitting.
If you already partition the data yourself, pass a rank-local `PreparedData` instance.

```python
# train.py
import os

import torch
import torch.distributed as dist

from torchgmm.clustering import KMeans

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
try:
    X = torch.load("data.pt", map_location="cpu", weights_only=True)
    estimator = KMeans(3, accelerator="gpu").fit(X)
finally:
    dist.destroy_process_group()
```

Run this example on two local GPUs with `torchrun --standalone --nproc-per-node=2 train.py`.
For multiple nodes, use the same script with your cluster's rendezvous settings.

### Implemented Models

Currently, TorchGMM implements two different models:

- [GaussianMixture](https://torchgmm.readthedocs.io/en/latest/generated/torchgmm.bayes.GaussianMixture.html)
- [K-Means](https://torchgmm.readthedocs.io/en/latest/generated/torchgmm.clustering.KMeans.html)
- [PreparedData](https://torchgmm.readthedocs.io/en/latest/generated/torchgmm.base.data.PreparedData.html)

## Contribution

If you found a bug or you want to propose a new feature, please use the [issue tracker](https://github.com/CSOgroup/cellcharter/issues).

## License

TorchGMM is licensed under the [MIT License](https://github.com/CSOgroup/torchgmm/blob/main/LICENSE).
