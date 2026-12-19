#!/usr/bin/env bash
# Install the package and prepare data on a fresh RunPod pod.
set -euo pipefail
cd "$(dirname "$0")/.."
pip install -q -e ".[dev,jax]"
nvidia-smi --query-gpu=name,memory.total --format=csv
[ -f data/fineweb/DONE ] || python scripts/prepare_data.py
pytest -q tests
