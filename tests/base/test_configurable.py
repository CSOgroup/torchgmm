from dataclasses import dataclass

import pytest
import torch

from torchgmm.base.estimator.configurable import ConfigurableBaseEstimator
from torchgmm.base.nn import Configurable


@dataclass
class Config:
    pass


class MixedModel(Configurable[Config], torch.nn.Module):
    def __init__(self, config):
        super().__init__(config)
        self.register_buffer("single", torch.zeros(1))
        self.register_buffer("double_value", torch.zeros(1, dtype=torch.float64))


class ModelOnly(ConfigurableBaseEstimator[MixedModel]):
    def __init__(self):
        super().__init__()


def test_model_only_mixed_dtype_roundtrip(tmp_path):
    estimator = ModelOnly()
    estimator.model_ = MixedModel(Config())
    estimator.model_.double_value.fill_(1 + 2**-40)
    estimator.save(tmp_path)
    for model in (ModelOnly.load(tmp_path).model_, estimator.model_.clone()):
        assert model.single.dtype == torch.float32
        assert model.double_value.item() == 1 + 2**-40
        assert model.double_value.data_ptr() != estimator.model_.double_value.data_ptr()

    (tmp_path / "model" / "parameters.pt").unlink()
    with pytest.raises(RuntimeError, match="Incomplete model checkpoint"):
        ModelOnly.load(tmp_path)
