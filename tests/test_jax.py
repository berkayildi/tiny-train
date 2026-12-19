import json

import pytest
from conftest import TINY

pytest.importorskip("flax")

from tiny_train.jax_train import main


def test_jax_run_learns(shards, tmp_path):
    result = main(
        [
            "--config",
            TINY,
            "--data",
            shards,
            "--precision",
            "fp32",
            "--steps",
            "30",
            "--warmup-steps",
            "5",
            "--global-tokens",
            "512",
            "--lr",
            "3e-3",
            "--lr-warmup",
            "5",
            "--results",
            str(tmp_path / "r.jsonl"),
            "--loss-dir",
            str(tmp_path / "loss"),
        ]
    )
    curve = json.loads((tmp_path / "loss" / f"{result['name']}.json").read_text())
    assert curve[-1]["loss"] < curve[0]["loss"]
    assert result["setup"] == "jax"


def test_bf16_keeps_fp32_residual():
    import jax.numpy as jnp
    from flax import nnx

    from tiny_train.config import load_config
    from tiny_train.jax_train import GPT

    cfg = load_config(TINY)
    model = GPT(cfg, jnp.bfloat16, nnx.Rngs(0))
    idx = jnp.zeros((1, cfg.block_size), jnp.int32)
    x = (model.wte(idx) + model.wpe(jnp.arange(cfg.block_size))).astype(jnp.float32)
    assert model.wte(idx).dtype == jnp.float32
    assert model.blocks[0](x).dtype == jnp.float32
    assert model(jnp.zeros((1, cfg.block_size), jnp.int32)).dtype == jnp.float32
