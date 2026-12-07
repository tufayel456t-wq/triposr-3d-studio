# TripoSR 3D Studio

A self-hosted **Tripo AI 3D Model Generator** web studio powered by the open-source **[VAST-AI-Research/TripoSR](https://github.com/VAST-AI-Research/TripoSR)** neural 3D reconstruction model (MIT License).

Turn any **2D photo/image** or **hand-drawn sketch** into a real, textured 3D model (`.GLB` & `.OBJ`) ready for **Blender, Unity, Unreal Engine, Three.js, and 3D printing**—running locally on your own GPU or CPU, or deployed on **HuggingFace Spaces**.

## Features
- **Image to 3D (Real Neural AI):** Upload any PNG/JPG/WebP image with automatic background removal (`rembg`) and reconstruct a full 3D mesh with baked vertex colors.
- **Sketch to 3D:** Draw directly on the built-in 2D canvas and convert your sketch into a 3D model with TripoSR.
- **Examples Gallery:** One-click showcase images (`Chair`, `Robot`, `Hamburger`, `Fox`, `House`, `Horse`, `Teapot`, `Unicorn`, etc.).
- **Zero-Dependency WebGL PBR Viewer:** Interactive 360° orbit/zoom, turntable spin, `Textured / Clay / Normals / Wireframe` shading modes, and live PBR lighting controls.
- **1-Click Export:** Download `.GLB` (glTF 2.0), `.OBJ`, and `.PNG` renders.
- **Works on CPU & GPU:** Automatically uses NVIDIA CUDA GPU if present (~1s generation) or runs on CPU (~25–50s generation) with a built-in `scikit-image` marching cubes fallback (no C++ compiler required!).

---

## Quick Start (Windows)
1. Install **Python 3.10–3.12** and **Git**.
2. Clone this repo:
   ```cmd
   git clone https://github.com/tufayel456t-wq/triposr-3d-studio.git
   cd triposr-3d-studio
   ```
3. Double-click **`start.bat`** (or run `start.bat` in Command Prompt).
4. Your browser will open automatically at **`http://localhost:7860`**.

## Quick Start (Linux / macOS)
```bash
git clone https://github.com/tufayel456t-wq/triposr-3d-studio.git
cd triposr-3d-studio
chmod +x start.sh
./start.sh
```
Then open **`http://localhost:7860`** in your browser.

## Deploy Free Online (HuggingFace Spaces — Docker)
1. Go to [huggingface.co/new-space](https://huggingface.co/new-space).
2. Choose **Docker (Blank)** as the Space SDK and select CPU Basic (free) or GPU.
3. Upload or push this repository to your HuggingFace Space.
4. HuggingFace builds the included `Dockerfile` and gives you a live public URL you can open from **any phone or PC**!

## Google Colab (Free T4 GPU — ~1 Second per 3D Model!)
```python
!git clone https://github.com/tufayel456t-wq/triposr-3d-studio.git
%cd triposr-3d-studio
!git clone --depth=1 https://github.com/VAST-AI-Research/TripoSR.git
!pip install -q -r requirements.txt pyngrok
from pyngrok import ngrok
print("Open:", ngrok.connect(7860))
!uvicorn app:app --host 0.0.0.0 --port 7860
```

## License
Application code is MIT licensed. Powered by [VAST-AI-Research/TripoSR](https://github.com/VAST-AI-Research/TripoSR) (MIT License).
