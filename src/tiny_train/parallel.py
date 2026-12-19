"""Process group setup and model wrappers for DDP, FSDP2 and FP8."""

import os
from contextlib import contextmanager, nullcontext

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.nn.parallel import DistributedDataParallel as DDP

SETUPS = ("single", "ddp", "fsdp2")
PRECISIONS = ("fp32", "bf16", "fp8")


def init_dist() -> tuple[int, int, str]:
    """Start the process group if torchrun set it, and return rank, world size and device."""
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local)
        device = f"cuda:{local}"
    else:
        device = "cpu"
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if device.startswith("cuda") else "gloo")
    return rank, world, device


def apply_fp8(model: nn.Module) -> nn.Module:
    """Swap block linears for torchao Float8Linear with tensorwise scaling."""
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    def keep(m: nn.Module, fqn: str) -> bool:
        return (
            isinstance(m, nn.Linear)
            and fqn.startswith("blocks.")
            and m.in_features % 16 == 0
            and m.out_features % 16 == 0
        )

    return convert_to_float8_training(model, module_filter_fn=keep, config=Float8LinearConfig())


def wrap(model: nn.Module, setup: str, precision: str, device: str) -> nn.Module:
    """Apply FP8, then the parallel wrapper for the setup."""
    if setup not in SETUPS or precision not in PRECISIONS:
        raise ValueError(f"bad setup or precision: {setup}, {precision}")
    if precision == "fp8":
        model = apply_fp8(model)
    if setup == "ddp":
        ids = [torch.device(device).index] if device.startswith("cuda") else None
        return DDP(model, device_ids=ids)
    if setup == "fsdp2":
        dtype = torch.float32 if precision == "fp32" else torch.bfloat16
        mp = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32)
        kind = "cuda" if device.startswith("cuda") else "cpu"
        mesh = init_device_mesh(kind, (dist.get_world_size(),))
        for block in model.blocks:
            fully_shard(block, mesh=mesh, mp_policy=mp)
        fully_shard(model, mesh=mesh, mp_policy=mp)
    return model


@contextmanager
def grad_sync(model: nn.Module, enabled: bool):
    """Skip the gradient all-reduce on accumulation steps that are not the last."""
    model = getattr(model, "_orig_mod", model)
    if isinstance(model, DDP) and not enabled:
        with model.no_sync():
            yield
    elif hasattr(model, "set_requires_gradient_sync"):
        model.set_requires_gradient_sync(enabled)
        yield
    else:
        with nullcontext():
            yield


def autocast(precision: str, setup: str, device: str):
    """Return the autocast context for the precision."""
    if precision == "fp32" or setup == "fsdp2":
        return nullcontext()
    kind = "cuda" if device.startswith("cuda") else "cpu"
    return torch.autocast(kind, dtype=torch.bfloat16)


def all_mean(x: torch.Tensor) -> torch.Tensor:
    """Average a tensor over all ranks."""
    if dist.is_initialized():
        x = x.clone()
        dist.all_reduce(x)
        x /= dist.get_world_size()
    return x
