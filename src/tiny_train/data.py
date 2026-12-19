"""Token loader over uint16 shard files."""

from glob import glob

import numpy as np
import torch


class TokenLoader:
    """Sample random token windows from memory-mapped shards."""

    def __init__(self, pattern: str, block_size: int, batch: int, seed: int, device: str):
        paths = sorted(glob(pattern))
        if not paths:
            raise FileNotFoundError(f"no shards match {pattern}")
        self.shards = [np.memmap(p, dtype=np.uint16, mode="r") for p in paths]
        sizes = np.array([len(s) - block_size - 1 for s in self.shards], dtype=np.float64)
        if (sizes <= 0).any():
            raise ValueError("a shard is shorter than block_size + 1")
        self.weights = sizes / sizes.sum()
        self.block_size, self.batch, self.device = block_size, batch, device
        self.rng = np.random.default_rng(seed)

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one (inputs, targets) batch."""
        t = self.block_size
        shard_ids = self.rng.choice(len(self.shards), size=self.batch, p=self.weights)
        rows = []
        for sid in shard_ids:
            shard = self.shards[sid]
            start = self.rng.integers(0, len(shard) - t - 1)
            rows.append(np.asarray(shard[start : start + t + 1], dtype=np.int64))
        buf = torch.from_numpy(np.stack(rows))
        if self.device.startswith("cuda"):
            buf = buf.pin_memory().to(self.device, non_blocking=True)
        return buf[:, :-1], buf[:, 1:]


def write_shard(path: str, tokens: np.ndarray) -> None:
    """Write tokens as a uint16 shard file."""
    np.asarray(tokens, dtype=np.uint16).tofile(path)
