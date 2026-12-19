"""Model and run configs."""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    """GPT model shape and memory settings."""

    name: str = "gpt-124m"
    n_layer: int = 12
    n_embd: int = 768
    n_head: int = 12
    block_size: int = 1024
    vocab_size: int = 50304
    micro_batch: int = 16
    checkpoint: bool = False


def load_config(path: str | Path) -> ModelConfig:
    """Load a ModelConfig from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text())
    known = {f.name for f in fields(ModelConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return ModelConfig(**raw)
