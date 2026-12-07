@echo off
setlocal
cd /d "%~dp0"

if not exist "TripoSR" (
  echo Cloning VAST-AI-Research/TripoSR...
  git clone --depth=1 https://github.com/VAST-AI-Research/TripoSR.git
)

if not exist ".venv" (
  echo Creating Python virtual environment...
  python -m venv .venv
)

call .venv\Scripts\activate.bat
pip install --upgrade pip

where nvidia-smi >nul 2>nul
if %errorlevel%==0 (
  echo NVIDIA GPU detected - installing PyTorch with CUDA...
  pip install torch torchvision
) else (
  echo No NVIDIA GPU detected - installing PyTorch CPU...
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
)

pip install -r requirements.txt

echo.
echo Starting TripoSR 3D Studio at http://localhost:7860
start http://localhost:7860
uvicorn app:app --host 0.0.0.0 --port 7860
