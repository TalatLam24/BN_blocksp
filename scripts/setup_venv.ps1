# Setup script for a fresh checkout (Windows PowerShell).
# Run from the repo root:  .\scripts\setup_venv.ps1

$ErrorActionPreference = "Stop"

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

Write-Host ""
Write-Host "venv created and requirements installed."
Write-Host "Install PyTorch/CUDA separately per GPU (see docs/14-compute-and-hardware.md)."
