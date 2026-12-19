"""JAX and Flax NNX baseline of the GPT model, on one device."""

import argparse
import json
import time
from datetime import date
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from tiny_train.config import ModelConfig, load_config
from tiny_train.data import TokenLoader
from tiny_train.model import flops_per_token
from tiny_train.train import PEAK_TFLOPS

INIT = nnx.initializers.normal(0.02)


class Block(nnx.Module):
    """Pre-norm transformer block with an FP32 residual stream and LayerNorm."""

    def __init__(self, cfg: ModelConfig, dtype, rngs: nnx.Rngs):
        d = cfg.n_embd
        proj_init = nnx.initializers.normal(0.02 / (2 * cfg.n_layer) ** 0.5)
        self.n_head = cfg.n_head
        self.ln1 = nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)
        self.qkv = nnx.Linear(d, 3 * d, kernel_init=INIT, dtype=dtype, rngs=rngs)
        self.attn_proj = nnx.Linear(d, d, kernel_init=proj_init, dtype=dtype, rngs=rngs)
        self.ln2 = nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)
        self.fc = nnx.Linear(d, 4 * d, kernel_init=INIT, dtype=dtype, rngs=rngs)
        self.mlp_proj = nnx.Linear(4 * d, d, kernel_init=proj_init, dtype=dtype, rngs=rngs)

    def __call__(self, x):
        b, t, c = x.shape
        q, k, v = jnp.split(self.qkv(self.ln1(x)), 3, axis=-1)
        q, k, v = (z.reshape(b, t, self.n_head, c // self.n_head) for z in (q, k, v))
        y = jax.nn.dot_product_attention(q, k, v, is_causal=True).reshape(b, t, c)
        x = x + self.attn_proj(y).astype(x.dtype)
        return x + self.mlp_proj(jax.nn.gelu(self.fc(self.ln2(x)), approximate=True)).astype(
            x.dtype
        )


class GPT(nnx.Module):
    """GPT-2 with tied input and output embeddings."""

    def __init__(self, cfg: ModelConfig, dtype, rngs: nnx.Rngs):
        self.wte = nnx.Embed(cfg.vocab_size, cfg.n_embd, embedding_init=INIT, rngs=rngs)
        self.wpe = nnx.Embed(cfg.block_size, cfg.n_embd, embedding_init=INIT, rngs=rngs)
        self.blocks = nnx.List([Block(cfg, dtype, rngs) for _ in range(cfg.n_layer)])
        self.ln_f = nnx.LayerNorm(cfg.n_embd, epsilon=1e-5, rngs=rngs)
        self.dtype = dtype

    def __call__(self, idx):
        x = (self.wte(idx) + self.wpe(jnp.arange(idx.shape[1]))).astype(jnp.float32)
        for block in self.blocks:
            x = block(x)
        head = self.wte.embedding[...].astype(self.dtype)
        return (self.ln_f(x).astype(self.dtype) @ head.T).astype(jnp.float32)


def loss_fn(model: GPT, x, y):
    return optax.softmax_cross_entropy_with_integer_labels(model(x), y).mean()


def make_tx(lr: float, warmup: int, steps: int) -> optax.GradientTransformation:
    """Return AdamW with the PyTorch schedule and weight decay on matrices only."""
    cosine = optax.cosine_decay_schedule(lr, max(1, steps - warmup), alpha=0.1)
    sched = optax.join_schedules(
        [optax.linear_schedule(lr / warmup, lr, warmup - 1), cosine], [warmup]
    )
    mask = lambda params: jax.tree.map(lambda p: p.ndim >= 2, params)
    return optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=0.1, mask=mask),
    )


@nnx.jit
def grad_step(model: GPT, x, y):
    return nnx.value_and_grad(loss_fn)(model, x, y)


@nnx.jit
def apply_step(model: GPT, opt: nnx.Optimizer, grads):
    opt.update(model, grads)


def main(argv=None) -> dict:
    """Train on one device, then write one result line and the loss curve."""
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    p.add_argument("--data", default="data/fineweb/*.bin")
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--global-tokens", type=int, default=524288)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--lr-warmup", type=int, default=100)
    p.add_argument("--results", default="bench/results.jsonl")
    p.add_argument("--loss-dir", default="bench/loss")
    p.add_argument("--tag", default="")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    dtype = jnp.bfloat16 if args.precision == "bf16" else jnp.float32
    model = GPT(cfg, dtype, nnx.Rngs(args.seed))
    opt = nnx.Optimizer(model, make_tx(args.lr, args.lr_warmup, args.steps), wrt=nnx.Param)
    tokens_per_micro = cfg.micro_batch * cfg.block_size
    if args.global_tokens % tokens_per_micro or args.global_tokens < tokens_per_micro:
        raise ValueError(f"global tokens {args.global_tokens} not divisible by {tokens_per_micro}")
    accum = args.global_tokens // tokens_per_micro
    loader = TokenLoader(args.data, cfg.block_size, cfg.micro_batch, args.seed, "cpu")

    name = f"{cfg.name}-jax-{args.precision}-1gpu" + (f"-{args.tag}" if args.tag else "")
    losses, t0 = [], None
    for step in range(args.steps):
        if step == args.warmup_steps:
            jax.block_until_ready(nnx.state(model))
            t0 = time.perf_counter()
        total, grads = 0.0, None
        for _ in range(accum):
            x, y = (jnp.asarray(t.numpy()) for t in loader.next())
            loss, g = grad_step(model, x, y)
            grads = g if grads is None else jax.tree.map(jnp.add, grads, g)
            total += loss
        grads = jax.tree.map(lambda a: a / accum, grads)
        apply_step(model, opt, grads)
        if step % 10 == 0 or step == args.steps - 1:
            value = float(total / accum)
            losses.append({"step": step, "loss": value})
            print(f"{name} step {step} loss {value:.4f}", flush=True)
    jax.block_until_ready(nnx.state(model))
    timed = args.steps - args.warmup_steps
    tps = args.global_tokens * timed / (time.perf_counter() - t0) if t0 else float("nan")
    dev = jax.devices()[0]
    kind = getattr(dev, "device_kind", "cpu")
    peak = (
        next((v for k, v in PEAK_TFLOPS.items() if k in kind), None)
        if dev.platform == "gpu"
        else None
    )
    mfu = flops_per_token(cfg) * tps / (peak * 1e12) if peak else None
    stats = dev.memory_stats() if dev.platform == "gpu" else None

    result = {
        "date": date.today().isoformat(),
        "name": name,
        "model": cfg.name,
        "setup": "jax",
        "precision": args.precision,
        "gpus": 1,
        "tag": args.tag,
        "device": kind,
        "steps": args.steps,
        "tokens_per_s": round(tps, 1),
        "mfu": round(mfu, 4) if mfu is not None else None,
        "peak_mem_gb": round(stats["peak_bytes_in_use"] / 2**30, 2) if stats else None,
        "final_loss": round(losses[-1]["loss"], 4),
    }
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    with open(args.results, "a") as f:
        f.write(json.dumps(result) + "\n")
    Path(args.loss_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.loss_dir) / f"{name}.json").write_text(json.dumps(losses))
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    main()
