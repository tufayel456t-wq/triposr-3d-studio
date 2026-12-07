# Tripo3D Multi-Engine Studio (Hunyuan3D-2 HD + Tripo API + TripoSR)

A self-hosted **Tripo AI 3D Model Generator Studio** supporting **3 real 3D AI engines** in one sleek WebGL PBR studio:

| Engine | Quality & Best For | Speed | Cost / Key |
|---|---|---|---|
| **Hunyuan3D-2 HD (Tencent)** | Realistic human faces, characters, clothes & 2K UV textures | ~20–40s (ZeroGPU) | **Free** (optional `HF_TOKEN` for higher quota) |
| **Tripo Official API (v2.5 / v3.0)** | Production 4K PBR UV textures, Text-to-3D & Image-to-3D | ~15–30s (Cloud) | Requires `TRIPO_API_KEY` from [platform.tripo3d.ai](https://platform.tripo3d.ai/api-keys) |
| **TripoSR Local (VAST-AI)** | Offline props, furniture, toys, sketches (CPU or GPU) | ~1s GPU / ~35s CPU | **100% Free & Offline** |

## Features
- **Image to 3D, Text to 3D, Sketch to 3D & Examples Gallery**
- **Real UV Texture + PBR WebGL Viewer** (`MBN2` streaming for both UV-textured `.GLB` from Hunyuan3D-2 / Tripo API and vertex-color TripoSR meshes)
- **Shading & Studio Controls:** `Textured / Clay / Normals / Wireframe`, Metallic, Roughness, Light Rotation, 360° Orbit & Turntable
- **1-Click Export:** `.GLB` (glTF 2.0 with PBR textures), `.OBJ`, and `.PNG`
- **Built-in API Keys Modal:** Set `TRIPO_API_KEY`, `HF_TOKEN`, or custom `Hunyuan3D-2` Space URL at runtime (stored in memory only).

---

## Option 1: Free Public Web App (HuggingFace Spaces — Works on Phone & PC!)
1. Open [huggingface.co/new-space](https://huggingface.co/new-space) and create a new Space.
2. Select **Docker → Blank** (CPU Basic is free!).
3. Upload or push this repository (`tufayel456t-wq/triposr-3d-studio`) to the Space.
4. *(Optional)* In Space **Settings → Variables & Secrets**, add `HF_TOKEN` (for Hunyuan3D-2 HD ZeroGPU) or `TRIPO_API_KEY` (for Tripo v2.5/v3.0 4K PBR).
5. Open your Space URL from any phone or computer!

## Option 2: Free NVIDIA T4 GPU on Google Colab (Fastest Free Setup)
Open [colab.research.google.com](https://colab.research.google.com) → **Runtime → Change runtime type → T4 GPU**, and run:
```python
!git clone https://github.com/tufayel456t-wq/triposr-3d-studio.git
%cd triposr-3d-studio
!git clone --depth=1 https://github.com/VAST-AI-Research/TripoSR.git
!pip install -q -r requirements.txt pyngrok
from pyngrok import ngrok
print("Open Studio URL:", ngrok.connect(7860))
!uvicorn app:app --host 0.0.0.0 --port 7860
```

## Option 3: Windows / Linux / macOS (Local PC)
```bash
git clone https://github.com/tufayel456t-wq/triposr-3d-studio.git
cd triposr-3d-studio
```
- **Windows:** Double-click `start.bat`
- **Linux / macOS:** `chmod +x start.sh && ./start.sh`
- Open **`http://localhost:7860`** in your browser.

### Environment Variables (Optional)
```bash
export TRIPO_API_KEY="tsk_..."
export TRIPO_MODEL_VERSION="v2.5-20250123"
export HF_TOKEN="hf_..."
export HUNYUAN_SPACE="tencent/Hunyuan3D-2"
```

## License
MIT License. Integrates [VAST-AI-Research/TripoSR](https://github.com/VAST-AI-Research/TripoSR), [Tencent/Hunyuan3D-2](https://github.com/Tencent/Hunyuan3D-2), and [Tripo OpenAPI](https://developers.tripo3d.ai/).
