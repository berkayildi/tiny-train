# tiny-train

> Train a small GPT on 2 GPUs with DDP, FSDP2 and FP8, then benchmark and profile each setup.

- Last update: 2026-12-19

---

## Summary

- Goal: train a GPT-2 style model on 1 and 2 GPUs. Compare DDP, FSDP2, BF16 and FP8.
- Each setup reports tokens per second, MFU, peak memory per GPU and loss against the BF16 baseline.
- Each setup gets a PyTorch profiler trace and a short note on its bottleneck.
- Hardware: 2 H100 GPUs on RunPod, billed by the second. FP8 needs H100.
- Budget: about $5 an hour, under $50 in total.
- Design decisions are in [docs/design.md](docs/design.md).
- Tests run on CPU, so no GPU is needed for development.

## Roadmap

| Phase | Setup                   | GPUs | Measures                                  |
| ----- | ----------------------- | ---- | ----------------------------------------- |
| 1     | Baseline, FP32 and BF16 | 1    | Tokens/s, MFU, memory, loss               |
| 2     | DDP                     | 2    | Scaling efficiency against 1 GPU          |
| 3     | FSDP2                   | 2    | Memory per GPU, largest model that fits   |
| 4     | FP8 with torchao        | 1, 2 | Speed-up and loss against BF16            |
| 5     | Profiling               | 2    | Compute and communication overlap, traces |
| 6     | JAX baseline            | 1    | Tokens/s and loss against PyTorch         |
| 7     | Publish                 | -    | Results table, charts, public repo        |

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

Results go here after each phase. Each row gives the setup, the model size and the measures.

<!-- results:start -->

| Setup | Precision | Model | GPUs | Tokens/s | MFU | Peak memory (GB) | Loss |
| ----- | --------- | ----- | ---- | -------- | --- | ---------------- | ---- |

<!-- results:end -->

## Licence

MIT. See [LICENSE](LICENSE).
