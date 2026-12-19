import json

import pytest
from conftest import TINY

from tiny_train.train import lr_at, main


def base_args(shards, tmp_path, *extra):
    return [
        "--config",
        TINY,
        "--data",
        shards,
        "--no-compile",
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
        "--trace-dir",
        str(tmp_path / "traces"),
        *extra,
    ]


def test_lr_schedule():
    assert lr_at(0, 100, 1.0, 10) == pytest.approx(0.1)
    assert lr_at(10, 100, 1.0, 10) == pytest.approx(1.0)
    assert lr_at(100, 100, 1.0, 10) == pytest.approx(0.1)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_single_run_learns(shards, tmp_path, precision):
    result = main(
        base_args(
            shards, tmp_path, "--steps", "30", "--warmup-steps", "5", "--precision", precision
        )
    )
    curve = json.loads((tmp_path / "loss" / f"{result['name']}.json").read_text())
    assert curve[-1]["loss"] < curve[0]["loss"]
    assert result["tokens_per_s"] > 0
    assert (
        json.loads((tmp_path / "r.jsonl").read_text())["name"]
        == f"gpt-tiny-single-{precision}-1gpu"
    )


def test_profile_writes_trace(shards, tmp_path):
    main(base_args(shards, tmp_path, "--steps", "8", "--warmup-steps", "2", "--profile"))
    assert list((tmp_path / "traces").glob("*.json"))


def test_setup_must_match_world_size(shards, tmp_path):
    with pytest.raises(ValueError, match="world size"):
        main(base_args(shards, tmp_path, "--setup", "ddp", "--steps", "2"))
