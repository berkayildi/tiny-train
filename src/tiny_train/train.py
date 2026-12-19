"""Training loop for all PyTorch setups, with benchmark and profiler output."""

import argparse
import json
import math
import time
from datetime import date
from pathlib import Path

import torch
import torch.distributed as dist

from tiny_train.config import load_config
from tiny_train.data import TokenLoader
from tiny_train.model import GPT, flops_per_token
from tiny_train.parallel import PRECISIONS, SETUPS, all_mean, autocast, grad_sync, init_dist, wrap

PEAK_TFLOPS = {"H100 PCIe": 756.0, "H100": 989.0}


def peak_tflops(device: str) -> float | None:
    """Return the dense BF16 peak for the GPU, or None if it is unknown."""
    if not device.startswith("cuda"):
        return None
    name = torch.cuda.get_device_name(device)
    for key, value in PEAK_TFLOPS.items():
        if key in name:
            return value
    return None


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    """Return the learning rate: linear warmup, then cosine decay to 10% of peak."""
    if step < warmup:
        return peak * (step + 1) / warmup
    ratio = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, ratio))))


def make_optimizer(model: torch.nn.Module, lr: float, fused: bool) -> torch.optim.Optimizer:
    """Return AdamW with weight decay on matrices only."""
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    other = [p for p in params if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=fused)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--setup", choices=SETUPS, default="single")
    p.add_argument("--precision", choices=PRECISIONS, default="bf16")
    p.add_argument("--data", default="data/fineweb/*.bin")
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--warmup-steps", type=int, default=20, help="steps left out of the timing")
    p.add_argument("--global-tokens", type=int, default=524288)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--lr-warmup", type=int, default=100)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--results", default="bench/results.jsonl")
    p.add_argument("--loss-dir", default="bench/loss")
    p.add_argument("--trace-dir", default="docs/traces")
    p.add_argument("--tag", default="", help="run kind, such as loss or profile")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    """Train, then write one result line and the loss curve. Return the result."""
    args = parse_args(argv)
    rank, world, device = init_dist()
    cfg = load_config(args.config)
    if (args.setup == "single") != (world == 1):
        raise ValueError(f"setup {args.setup} does not match world size {world}")
    torch.manual_seed(args.seed)
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = args.precision != "fp32"
        torch.backends.cudnn.allow_tf32 = args.precision != "fp32"

    model = GPT(cfg).to(device)
    model = wrap(model, args.setup, args.precision, device)
    if args.compile:
        model = torch.compile(model)
    opt = make_optimizer(model, args.lr, fused=device.startswith("cuda"))

    tokens_per_micro = cfg.micro_batch * cfg.block_size * world
    if args.global_tokens % tokens_per_micro or args.global_tokens < tokens_per_micro:
        raise ValueError(f"global tokens {args.global_tokens} not divisible by {tokens_per_micro}")
    accum = args.global_tokens // tokens_per_micro
    loader = TokenLoader(args.data, cfg.block_size, cfg.micro_batch, args.seed + rank, device)

    name = f"{cfg.name}-{args.setup}-{args.precision}-{world}gpu" + (
        f"-{args.tag}" if args.tag else ""
    )
    prof = None
    if args.profile:
        Path(args.trace_dir).mkdir(parents=True, exist_ok=True)
        acts = [torch.profiler.ProfilerActivity.CPU]
        if device.startswith("cuda"):
            acts.append(torch.profiler.ProfilerActivity.CUDA)
        trace = Path(args.trace_dir) / f"{name}-rank{rank}.json"
        prof = torch.profiler.profile(
            activities=acts,
            schedule=torch.profiler.schedule(wait=1, warmup=2, active=3, repeat=1),
            on_trace_ready=lambda p: p.export_chrome_trace(str(trace)),
        )
        prof.start()

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    losses, t0 = [], None
    for step in range(args.steps):
        if step == args.warmup_steps:
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, args.lr, args.lr_warmup)
        loss_sum = torch.zeros((), device=device)
        for micro in range(accum):
            x, y = loader.next()
            with grad_sync(model, micro == accum - 1), autocast(args.precision, args.setup, device):
                loss = model(x, y) / accum
            loss.backward()
            loss_sum += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if prof is not None:
            prof.step()
        if step % 10 == 0 or step == args.steps - 1:
            value = all_mean(loss_sum).item()
            losses.append({"step": step, "loss": value})
            if rank == 0:
                gn = norm.full_tensor() if hasattr(norm, "full_tensor") else norm
                print(f"{name} step {step} loss {value:.4f} norm {gn.item():.3f}", flush=True)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    if prof is not None:
        prof.stop()
    timed = args.steps - args.warmup_steps
    elapsed = time.perf_counter() - t0 if t0 is not None else float("nan")
    tps = args.global_tokens * timed / elapsed if timed > 0 else float("nan")
    peak = peak_tflops(device)
    mfu = flops_per_token(cfg) * tps / (peak * 1e12 * world) if peak else None
    mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.startswith("cuda") else None

    result = {
        "date": date.today().isoformat(),
        "name": name,
        "model": cfg.name,
        "setup": args.setup,
        "precision": args.precision,
        "gpus": world,
        "tag": args.tag,
        "device": torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu",
        "steps": args.steps,
        "tokens_per_s": round(tps, 1),
        "mfu": round(mfu, 4) if mfu is not None else None,
        "peak_mem_gb": round(mem, 2) if mem is not None else None,
        "final_loss": round(losses[-1]["loss"], 4),
    }
    if rank == 0:
        Path(args.results).parent.mkdir(parents=True, exist_ok=True)
        with open(args.results, "a") as f:
            f.write(json.dumps(result) + "\n")
        Path(args.loss_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.loss_dir) / f"{name}.json").write_text(json.dumps(losses))
        print(json.dumps(result), flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()
    return result


if __name__ == "__main__":
    main()
