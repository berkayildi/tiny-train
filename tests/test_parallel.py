import json
import os
import socket
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp
from conftest import TINY

from tiny_train.train import main


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, argv, out):
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        RANK=str(rank),
        WORLD_SIZE=str(world),
        LOCAL_RANK=str(rank),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    torch.set_num_threads(1)
    result = main(argv)
    with open(f"{out}.{rank}", "w") as f:
        json.dump(result, f)


@pytest.mark.parametrize("setup", ["ddp", "fsdp2"])
def test_two_rank_run(shards, tmp_path, setup):
    argv = [
        "--config",
        TINY,
        "--data",
        shards,
        "--no-compile",
        "--setup",
        setup,
        "--precision",
        "fp32",
        "--steps",
        "12",
        "--warmup-steps",
        "2",
        "--global-tokens",
        "1024",
        "--lr",
        "3e-3",
        "--lr-warmup",
        "3",
        "--results",
        str(tmp_path / "r.jsonl"),
        "--loss-dir",
        str(tmp_path / "loss"),
    ]
    out = str(tmp_path / "out")
    mp.spawn(_worker, args=(2, _free_port(), argv, out), nprocs=2, join=True)
    results = [json.loads(Path(f"{out}.{r}").read_text()) for r in range(2)]
    assert results[0]["final_loss"] == results[1]["final_loss"]
    assert results[0]["gpus"] == 2
    curve = json.loads((tmp_path / "loss" / f"gpt-tiny-{setup}-fp32-2gpu.json").read_text())
    assert curve[-1]["loss"] < curve[0]["loss"]


def test_fp8_swaps_block_linears_only():
    from torchao.float8.float8_linear import Float8Linear

    from tiny_train.config import load_config
    from tiny_train.model import GPT
    from tiny_train.parallel import apply_fp8

    model = apply_fp8(GPT(load_config(TINY)))
    swapped = [n for n, m in model.named_modules() if isinstance(m, Float8Linear)]
    assert len(swapped) == 4 * 2
    assert all(n.startswith("blocks.") for n in swapped)
    assert model.lm_head.weight is model.wte.weight
