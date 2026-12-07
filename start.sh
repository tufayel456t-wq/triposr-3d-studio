#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d "TripoSR" ]; then
  echo "Cloning VAST-AI-Research/TripoSR..."
  git clone --depth=1 https://github.com/VAST-AI-Research/TripoSR.git
fi

if [ ! -d ".venv" ]; then
  echo "Creating Python virtual environment..."
  python3 -m venv .venv
fi

source .venv/bin/activate
pip install --upgrade pip

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU detected — installing PyTorch with CUDA..."
  pip install torch torchvision
else
  echo "No NVIDIA GPU detected — installing PyTorch CPU..."
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

pip install -r requirements.txt

echo ""
echo "Starting TripoSR 3D Studio at http://localhost:7860"
uvicorn app:app --host 0.0.0.0 --port 7860
