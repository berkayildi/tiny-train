import numpy as np
import pytest

from tiny_train.data import TokenLoader, write_shard


def test_batch_shape_and_shift(shards):
    loader = TokenLoader(shards, block_size=32, batch=4, seed=0, device="cpu")
    x, y = loader.next()
    assert x.shape == y.shape == (4, 32)
    assert (x[:, 1:] == y[:, :-1]).all()


def test_seeds_differ(shards):
    a = TokenLoader(shards, 32, 4, seed=0, device="cpu").next()[0]
    b = TokenLoader(shards, 32, 4, seed=1, device="cpu").next()[0]
    assert not (a == b).all()


def test_short_shard_fails(tmp_path):
    write_shard(str(tmp_path / "s.bin"), np.zeros(10))
    with pytest.raises(ValueError):
        TokenLoader(str(tmp_path / "*.bin"), 32, 1, 0, "cpu")
