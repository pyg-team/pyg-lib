import pytest
import torch

from pyg_lib.sampler import hetero_neighbor_sample


@pytest.mark.parametrize('replace', [False, True])
@pytest.mark.parametrize('temporal', [False, True])
def test_parallel_hetero_neighbor_sample(replace, temporal):
    # Two independent CSC groups. Each draws enough to refill its buffer.
    a, b = ('a', 'to', 'u'), ('b', 'to', 'u')
    n = 1024
    ptr = torch.arange(n + 1) * 100
    col = torch.arange(100).repeat(n)
    seed = torch.arange(n)
    kwargs = {}
    if temporal:
        kwargs = dict(
            node_time_dict={'a': torch.arange(100), 'b': torch.arange(100)},
            seed_time_dict={'u': torch.full((n,), 99)},
            disjoint=True,
        )

    def sample(ka, kb, rng_seed=42):
        torch.default_generator.manual_seed(rng_seed)
        return hetero_neighbor_sample(
            {a: ptr, b: ptr},
            {a: col, b: col},
            {'u': seed},
            {a: [ka], b: [kb]},
            csc=True,
            replace=replace,
            **kwargs,
        )[3]

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        if torch.get_num_threads() < 2:
            pytest.skip('Requires parallel CPU sampling')
        with torch.random.fork_rng(devices=[]):
            both = sample(10, 10)
            # A group's draws must not depend on the other group's fanout.
            assert torch.equal(both[a], sample(10, 0)[a])
            assert torch.equal(both[b], sample(0, 10)[b])
            assert not torch.equal(both[a], both[b])
            assert not torch.equal(both[a], sample(10, 10, rng_seed=43)[a])
            for edge in both.values():
                counts = torch.bincount(col[edge] // 10, minlength=10)
                assert (counts - n).abs().max() < n // 4
    finally:
        torch.set_num_threads(threads)
