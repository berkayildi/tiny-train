# tiny-train

> Train a small GPT on 2 GPUs with DDP, FSDP2 and FP8, then benchmark and profile each setup.

- Last update: 2026-12-20

---

## Summary

- Goal: train a GPT-2 style model on 1 and 2 GPUs. Compare DDP, FSDP2, BF16 and FP8.
- Each setup reports tokens per second, MFU, peak memory per GPU and loss against the BF16 baseline.
- Each setup gets a PyTorch profiler trace and a short note on its bottleneck.
- Status: all runs are done. Results, loss chart and profiling notes are in [Results](#results).
- Hardware: 2 H100 GPUs on RunPod, billed by the second. FP8 needs H100.
- Budget: $4.40 an hour for 1 GPU, $8.80 an hour for 2 GPUs, about $20 in total.
- Design decisions are in [docs/design.md](docs/design.md).
- Tests run on CPU, so no GPU is needed for development.

## Roadmap

| Phase | Setup                   | GPUs | Measures                                  |
| ----- | ----------------------- | ---- | ----------------------------------------- |
| 1     | Baseline, FP32 and BF16 | 1    | Tokens/s, MFU, memory, loss               |
| 2     | DDP                     | 2    | Scaling efficiency against 1 GPU          |
| 3     | FSDP2                   | 2    | Memory per GPU against DDP                |
| 4     | FP8 with torchao        | 1, 2 | Speed-up and loss against BF16            |
| 5     | Profiling               | 2    | Compute and communication overlap, traces |
| 6     | Publish                 | -    | Results table, charts, public repo        |

## Layout

| Path              | Content                                          |
| ----------------- | ------------------------------------------------ |
| `src/tiny_train/` | Model, data loader and training loop             |
| `configs/`        | Model sizes and run settings                     |
| `scripts/`        | RunPod setup and `torchrun` launch scripts       |
| `bench/`          | Benchmark runs and the scripts that make tables  |
| `tests/`          | CPU tests for the model, data and parallel setup |
| `docs/`           | Profiles, charts and a note for each phase       |

## Setup

1. Start a RunPod pod with 2 H100 GPUs and the PyTorch template.
2. Clone the repo: `git clone https://github.com/berkayildi/tiny-train.git`
3. Install the package: `pip install -e "tiny-train[dev]"`
4. Run the tests: `pytest tiny-train/tests`
5. Stop the pod after each session.

## Results

Measured on H100 80GB SXM on 2026-12-20. Runs use `torch.compile`, sequence length 1024 and FineWeb-Edu tokens. `gpt-124m` runs take 120 steps and `gpt-1.3b` runs take 50 steps. MFU uses 989 TFLOPS BF16 peak for each GPU. Loss is the last step and is not a model quality claim.

<!-- results:start -->

| Setup | Precision | Model | GPUs | Tokens/s | MFU | Peak memory (GB) | Loss |
| ----- | --------- | ----- | ---- | -------- | --- | ---------------- | ---- |
| single | fp32 | gpt-124m | 1 | 55,669 | 4.8% | 14.3 | 6.176 |
| single | bf16 | gpt-124m | 1 | 466,066 | 40.3% | 8.9 | 6.188 |
| ddp | bf16 | gpt-124m | 2 | 897,609 | 38.8% | 9.1 | 6.136 |
| ddp | bf16 | gpt-1.3b | 2 | 115,877 | 49.6% | 41.5 | 7.101 |
| single | bf16 | gpt-1.3b | 1 | 59,878 | 51.3% | 36.6 | 7.207 |
| fsdp2 | bf16 | gpt-124m | 2 | 674,833 | 29.2% | 15.0 | 6.127 |
| fsdp2 | bf16 | gpt-1.3b | 2 | 108,524 | 46.5% | 29.2 | 7.119 |
| single | fp8 | gpt-124m | 1 | 427,731 | 37.0% | 7.0 | 6.161 |
| single | fp8 | gpt-1.3b | 1 | 66,898 | 57.3% | 29.9 | 7.202 |
| ddp | fp8 | gpt-1.3b | 2 | 137,184 | 58.8% | 37.0 | 7.149 |
| fsdp2 | fp8 | gpt-1.3b | 2 | 113,904 | 48.8% | 24.7 | 7.126 |

<!-- results:end -->

### Findings

- BF16 is 8.4x faster than FP32 on `gpt-124m` and uses 38% less memory.
- DDP on 2 GPUs gives 96% scaling efficiency on `gpt-124m` and 97% on `gpt-1.3b`.
- FSDP2 cuts peak memory on `gpt-1.3b` from 41.5 GB to 29.2 GB for each GPU, at 6% lower throughput than DDP.
- FSDP2 on `gpt-124m` is 25% slower than DDP. The model is too small to hide the extra all-gather and reduce-scatter.
- FP8 makes `gpt-1.3b` 12% faster on 1 GPU and 18% faster with DDP. FP8 MFU is against the BF16 peak.
- FP8 makes `gpt-124m` 8% slower. Its matmuls are too small to pay for the FP8 casts.
- FP8 loss after 50 steps stays within 0.05 of BF16.

### Loss

![Training loss of gpt-124m, BF16, 1000 steps](docs/loss.png)

`gpt-124m` BF16 on 1 GPU for 1000 steps. Loss goes from 10.9 to 4.0.

### Profiling

Each trace covers 3 active steps on rank 0. The profiler adds overhead, so the throughput in a trace is lower than in the table.

| Run | GPU busy | Matmul | Communication | Communication overlapped with compute |
| --- | -------- | ------ | ------------- | ------------------------------------- |
| DDP, BF16, `gpt-124m` | 95% | 59% | 5% | 86% |
| FSDP2, BF16, `gpt-1.3b` | 96% | 59% | 15% | 93% |
| single, FP8, `gpt-1.3b` | 94% | 65% | 0% | - |

- Matmul and communication columns are shares of total kernel time.
- DDP overlaps most of its gradient all-reduce with the backward pass.
- FSDP2 on `gpt-1.3b` spends 15% of its kernel time on communication. It hides 93% of that time behind compute.
- Traces are 86 MB to 1 GB each, so they are not in git. `--profile` makes them again in `docs/traces/`. Open them in Perfetto.

## Licence

MIT. See [LICENSE](LICENSE).
