#!/usr/bin/env bash
# Install the package and prepare data on a fresh RunPod pod.
set -euo pipefail
cd "$(dirname "$0")/.."
pip install -q -e ".[dev]"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print(torch.__version__)"
[ -f data/fineweb/DONE ] || python scripts/prepare_data.py
pytest -q tests
