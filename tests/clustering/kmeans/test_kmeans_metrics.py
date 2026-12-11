# pylint: disable=missing-function-docstring
import torch

from torchgmm.base.data import PreparedData
from torchgmm.base.distributed import Collective
from torchgmm.clustering.kmeans.engine import _sample_rank_and_broadcast, kmeans_plus_plus_init


def test_kmeans_plus_plus_zero_distances():
    # All distances are zero if all datapoints are identical
    data = torch.ones((10, 3), dtype=torch.float32)
    prepared = PreparedData.from_array(data, torch.device("cpu"), torch.float32)
    centroids = kmeans_plus_plus_init(prepared, k=3, chunk_size=10)
    assert centroids.shape == (3, 3)
    assert torch.allclose(centroids, torch.ones((3, 3)))


def test_sample_rank_weights():
    class _FakeDistributed(Collective):
        def __init__(self):
            super().__init__(rank=0, world_size=2)

        def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
            return tensor

    coll = _FakeDistributed()
    # Choices must only be sampled from rank 1 when rank 0 has weight 0
    for _ in range(10):
        chosen = _sample_rank_and_broadcast(torch.tensor([0.0, 10.0]), coll, torch.device("cpu"))
        assert chosen == 1

    # Zero weights fall back cleanly to valid rank indices
    chosen_zero = _sample_rank_and_broadcast(torch.tensor([0.0, 0.0]), coll, torch.device("cpu"))
    assert chosen_zero in (0, 1)
