import torch

from torchgmm.base.data import PreparedData
from torchgmm.base.distributed import Collective


def test_preparation_owns_snapshot():
    x = torch.tensor([[-1.0], [1.0]])
    prepared = PreparedData.from_array(x, x.device, x.dtype)
    prepared.ensure_x2()
    x.mul_(2)
    torch.testing.assert_close(prepared.tensor, x / 2)
    torch.testing.assert_close(prepared.ensure_x2(), prepared.tensor.square())


def test_distributed_statistics_ignore_local_cache(monkeypatch):
    x = torch.tensor([[0.0], [2.0]])
    prepared = PreparedData.from_array(x, x.device, x.dtype)
    local = Collective.single()
    assert prepared.ensure_x_mean(1, local).item() == 1
    assert prepared.ensure_feature_var_mean(1, local) == 1

    # A second rank holds [4, 6]. Its sum, count, centered scatter and count follow.
    distributed = Collective(world_size=2)
    contributions = iter([10, 2, 10, 2])
    monkeypatch.setattr(distributed, "all_reduce_sum", lambda value: value.add_(next(contributions)))
    assert prepared.ensure_feature_var_mean(1, distributed) == 5
    assert prepared.ensure_x_mean(1, local).item() == 1
    assert prepared.ensure_feature_var_mean(1, local) == 1


def test_full_projection_fits_cuda_chunk_budget(monkeypatch):
    free = 40 * 1024**2
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, free))
    x = torch.empty(10000, 64)
    prepared = PreparedData(x, torch.device("cuda"), x.dtype, False, *x.shape)
    rows = prepared.resolve_chunk_size(None, 64, full_covariance=True)
    assert 0 < rows * 64 * 64 * x.element_size() <= free // 4
