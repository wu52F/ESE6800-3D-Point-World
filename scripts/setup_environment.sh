#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$PROJECT_ROOT"
export UV_CACHE_DIR="$PROJECT_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/cache/python"

if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  printf 'This environment recipe requires Linux x86_64.\n' >&2
  exit 1
fi
command -v uv >/dev/null
bash scripts/init_workspace.sh
if [[ ! -e .venv ]]; then
  uv venv --python 3.10 .venv
fi
.venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 10), "Expected Python 3.10 in .venv"'

uv pip install --python .venv/bin/python \
  torch==2.8.0+cu128 torchvision==0.23.0+cu128 \
  --constraint configs/requirements-resolved-cu128.txt \
  --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -c 'import torch; assert torch._C._GLIBCXX_USE_CXX11_ABI, "FlashAttention wheel requires CXX11 ABI"'
uv pip install --python .venv/bin/python \
  --override configs/dependency-overrides.txt \
  --constraint configs/requirements-resolved-cu128.txt \
  -r configs/requirements-pointworld-cu128.txt
uv pip freeze --python .venv/bin/python > logs/phase1/installed-packages.txt
printf 'Packages installed. Run .venv/bin/python scripts/check_environment.py to validate GPU execution.\n'
