#!/usr/bin/env bash
# Run every benchmark, loss run and profile. Pass a phase number to run one phase.
set -euo pipefail
cd "$(dirname "$0")/.."
PHASE="${1:-all}"
T="python -m tiny_train.train"
T2="torchrun --standalone --nproc_per_node=2 -m tiny_train.train"
C124=configs/gpt-124m.yaml
C1B=configs/gpt-1.3b.yaml
C6B=configs/gpt-6b.yaml
run() { [ "$PHASE" = all ] || [ "$PHASE" = "$1" ]; }

if run 1; then
  $T --config $C124 --precision fp32
  $T --config $C124 --precision bf16
  $T --config $C124 --precision bf16 --steps 1000 --tag loss
fi
if run 2; then
  $T2 --config $C124 --setup ddp --precision bf16
  $T2 --config $C1B --setup ddp --precision bf16 --steps 50 --warmup-steps 10
  $T --config $C1B --precision bf16 --steps 50 --warmup-steps 10
fi
if run 3; then
  $T2 --config $C124 --setup fsdp2 --precision bf16
  $T2 --config $C6B --setup fsdp2 --precision bf16 --steps 30 --warmup-steps 5
  $T2 --config $C6B --setup ddp --precision bf16 --steps 3 --warmup-steps 1 \
    || echo '{"name": "gpt-6b-ddp-bf16-2gpu", "model": "gpt-6b", "setup": "ddp", "precision": "bf16", "gpus": 2, "tag": "", "result": "OOM"}' >> bench/results.jsonl
fi
if run 4; then
  $T --config $C124 --precision fp8
  $T --config $C1B --precision fp8 --steps 50 --warmup-steps 10
  $T2 --config $C1B --setup ddp --precision fp8 --steps 50 --warmup-steps 10
  $T2 --config $C1B --setup fsdp2 --precision fp8 --steps 50 --warmup-steps 10
  $T --config $C124 --precision fp8 --steps 1000 --tag loss
fi
if run 5; then
  $T2 --config $C124 --setup ddp --precision bf16 --steps 8 --warmup-steps 2 --profile --tag profile
  $T2 --config $C1B --setup fsdp2 --precision bf16 --steps 8 --warmup-steps 2 --profile --tag profile
  $T --config $C1B --precision fp8 --steps 8 --warmup-steps 2 --profile --tag profile
fi
if run 6; then
  python -m tiny_train.jax_train --config $C124
  python -m tiny_train.jax_train --config $C124 --steps 1000 --tag loss
fi
python bench/make_table.py
