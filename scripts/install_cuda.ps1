# One-shot CUDA (or CPU) install for GNN_Bench.
# Default matches current PyTorch CUDA 12.8 wheels (e.g. 2.x+cu128).
#
# Usage (from repo root):
#   .\scripts\install_cuda.ps1
#   .\scripts\install_cuda.ps1 -CudaTag cu121
#   .\scripts\install_cuda.ps1 -CudaTag cpu
param(
    [ValidateSet("cu128", "cu124", "cu121", "cpu")]
    [string]$CudaTag = "cu128"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path "pyproject.toml")) {
    throw "Run from GNN_Bench repo root (pyproject.toml not found)."
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv not found on PATH. Install: https://docs.astral.sh/uv/"
}

if (-not (Test-Path ".venv")) {
    Write-Host "Creating .venv ..."
    uv venv
}

$py = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    throw "Expected venv python at $py"
}

$index = "https://download.pytorch.org/whl/$CudaTag"
Write-Host "Installing torch stack from $index ..."
uv pip install --python $py torch torchvision torchaudio --index-url $index

Write-Host "Installing gnn_bench (editable) ..."
uv pip install --python $py -e .

Write-Host "Verifying torch ..."
& $py -c @"
import torch
v = torch.__version__
ok = torch.cuda.is_available()
print(v, ok)
raise SystemExit(0 if (ok or '$CudaTag' == 'cpu') else 1)
"@

if ($LASTEXITCODE -ne 0) {
    throw "CUDA torch install verification failed (tag=$CudaTag)."
}

Write-Host "OK. Activate with: .\.venv\Scripts\Activate.ps1"
