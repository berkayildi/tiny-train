from pathlib import Path

import numpy as np
import pytest

from tiny_train.data import write_shard

ROOT = Path(__file__).resolve().parents[1]
TINY = str(ROOT / "configs" / "gpt-tiny.yaml")


@pytest.fixture
def shards(tmp_path):
    pattern = np.random.default_rng(0).integers(0, 512, size=97)
    for i in range(2):
        write_shard(str(tmp_path / f"shard{i}.bin"), np.tile(pattern, 200))
    return str(tmp_path / "*.bin")
