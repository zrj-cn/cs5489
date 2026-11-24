#!/usr/bin/env bash
# MANUAL environment setup (not run automatically). Creates an isolated venv
# for this project from an existing Python 3.11 interpreter.
#
#   bash track_b/scripts/setup_env.sh core    # numpy, pillow, pyyaml, requests (~25 MB)
#   bash track_b/scripts/setup_env.sh model   # + torch 2.14.0 cu126 and HF stack (several GB)
set -euo pipefail
cd "$(dirname "$0")/../.."   # repository root
. ./env.sh
PY=${TRACKB_PYTHON:-python3.11}   # any Python 3.11 interpreter

[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r track_b/requirements-core.txt
if [ "${1:-core}" = "model" ]; then
  .venv/bin/pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
  .venv/bin/pip install -r track_b/requirements-model.txt
  .venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
fi
