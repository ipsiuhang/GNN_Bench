#!/usr/bin/env bash
# One-shot CUDA (or CPU) install for GNN_Bench.
# Default matches current PyTorch CUDA 12.8 wheels (e.g. 2.x+cu128).
#
# Usage (from repo root):
#   ./scripts/install_cuda.sh
#   ./scripts/install_cuda.sh cu121
#   ./scripts/install_cuda.sh cpu
set -euo pipefail

CudaTag="${1:-cu128}"
case "$CudaTag" in
  cu128|cu124|cu121|cpu) ;;
  *)
    echo "Unsupported CudaTag='$CudaTag' (use cu128|cu124|cu121|cpu)" >&2
    exit 2
    ;;
esac

if [[ ! -f pyproject.toml ]]; then
  echo "Run from GNN_Bench repo root (pyproject.toml not found)." >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found on PATH. Install: https://docs.astral.sh/uv/" >&2
  exit 1
fi

if [[ ! -d .venv ]]; then
  echo "Creating .venv ..."
  uv venv
fi

if [[ -x .venv/bin/python ]]; then
  py=".venv/bin/python"
elif [[ -x .venv/Scripts/python.exe ]]; then
  py=".venv/Scripts/python.exe"
else
  echo "Expected venv python under .venv/" >&2
  exit 1
fi

index="https://download.pytorch.org/whl/${CudaTag}"
echo "Installing torch stack from ${index} ..."
uv pip install --python "$py" torch torchvision torchaudio --index-url "$index"

echo "Installing gnn_bench (editable) ..."
uv pip install --python "$py" -e .

echo "Verifying torch ..."
"$py" -c "
import torch
v = torch.__version__
ok = torch.cuda.is_available()
print(v, ok)
raise SystemExit(0 if (ok or '${CudaTag}' == 'cpu') else 1)
"

echo "OK. Activate with: source .venv/bin/activate"
