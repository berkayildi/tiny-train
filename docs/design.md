# Design

> Design decisions for all phases. Public scope and results are in [README.md](../README.md).

- Last update: 2026-12-20

---

## Summary

- GPU runs use two model sizes: `gpt-124m` and `gpt-1.3b`.
- Data is FineWeb-Edu `sample-10BT`, tokenised with GPT-2 `tiktoken` into `uint16` shards.
- Each benchmark run times 100 steps after 20 warmup steps and writes one JSON line.
- DDP, FSDP2 and FP8 share one training loop. A config flag selects the setup.
- The `gpt-6b` and JAX code passes the CPU tests. The budget does not include GPU runs for them.

## Models

| Config     | Layers | Width | Heads | Context | Parameters | Phases     |
| ---------- | ------ | ----- | ----- | ------- | ---------- | ---------- |
| `gpt-124m` | 12     | 768   | 12    | 1024    | 124M       | 1-5        |
| `gpt-1.3b` | 24     | 2048  | 16    | 1024    | 1.3B       | 2-5        |
| `gpt-6b`   | 40     | 3584  | 28    | 1024    | 6.3B       | None       |

- The model is GPT-2: pre-norm blocks, GELU MLP, tied embeddings, `scaled_dot_product_attention`.
- FP8 gives no speed-up on `gpt-124m`, because its matrix multiplies are small. Phase 4 also uses `gpt-1.3b`.
- `gpt-6b` needs about 100 GB with AdamW in FP32. It does not fit on one 80 GB GPU with DDP.
- FSDP2 on 2 GPUs keeps about 50 GB per GPU. Activation checkpointing is on for `gpt-6b`.
- Phase 3 compares FSDP2 and DDP memory per GPU on `gpt-1.3b`.

## Data

- `scripts/prepare_data.py` tokenises 0.5B tokens of FineWeb-Edu into `data/fineweb/*.bin`.
- Each document ends with the `<|endoftext|>` token.
- The loader reads the shards with `np.memmap` and takes random windows.
- Each rank uses its own seed. The CPU tests use a small random token file.

## Training

- AdamW, lr 6e-4, betas (0.9, 0.95), weight decay 0.1, gradient clip 1.0.
- Linear warmup for 100 steps, then cosine decay to 10% of the peak lr.
- Global batch is 0.5M tokens. Gradient accumulation fills the gap from the micro batch.
- `torch.compile` is on for all GPU runs.
- The loss run trains `gpt-124m` for 1000 steps in BF16.
- FP8 loss is the final loss of the 50-step `gpt-1.3b` runs against BF16.

## Parallel setups

- DDP: wrap the model in `DistributedDataParallel` with default buckets, then compile it.
- FSDP2: call `fully_shard` on each block, then on the root model.
- FSDP2 uses `MixedPrecisionPolicy` with BF16 parameters and FP32 gradient reduce.
- FP8: `torchao` `convert_to_float8_training` with tensorwise scaling. The output head stays in BF16.

## Benchmark method

- Each run does 20 warmup steps, then times 100 steps with `torch.cuda.synchronize()`.
- Tokens/s counts the global tokens over all GPUs.
- MFU = (6N + 12·L·d·T) × tokens/s ÷ (peak FLOPS × GPUs).
- Peak FLOPS: 989 TFLOPS BF16 on H100 SXM, 756 TFLOPS on H100 PCIe. FP8 MFU also uses the BF16 peak.
- Peak memory is `torch.cuda.max_memory_allocated()` on rank 0.
- Each run writes one JSON line to `bench/results.jsonl`.
- `bench/make_table.py` makes the README table and the charts in `docs/`.

## Profiling

- `torch.profiler` with wait=1, warmup=2, active=3 on each rank.
- Traces go to `docs/traces/` and open in Perfetto. They are too large for git.
- The README gives the kernel time split and the communication overlap for each trace.

## JAX baseline

- Install with `pip install -e ".[jax]"`.
- The model is the same GPT-2 in Flax NNX, with BF16 compute and `jax.jit`.
- The optimiser is `optax.adamw` with the same schedule.
