#!/usr/bin/env bash
# Create .venv with Python 3.12 and install the project's dependencies.
# Usage (from the repo root): ./setup.sh
set -euo pipefail

PYTHON="${PYTHON:-python3.12}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Python 3.12 not found."
    echo "  macOS:  brew install python@3.12"
    echo "  Ubuntu: sudo apt install python3.12 python3.12-venv"
    exit 1
fi

if [ ! -d .venv ]; then
    echo "Creating .venv with $("$PYTHON" --version)"
    "$PYTHON" -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python - <<'PY'
import torch
if torch.cuda.is_available():
    device = f"CUDA GPU ({torch.cuda.get_device_name(0)})"
elif torch.backends.mps.is_available():
    device = "Apple GPU (MPS)"
else:
    device = "CPU only"
print(f"torch {torch.__version__} installed, training will use: {device}")
PY

echo "Done. Activate the environment with: source .venv/bin/activate"
