import base64
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
import types
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import requests
import torch
import trimesh
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

APP_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = APP_DIR / "outputs"
STATIC_DIR = APP_DIR / "static"

_env_tsr = os.environ.get("TRIPOSR_DIR")
if _env_tsr and Path(_env_tsr).exists():
    TRIPOSR_DIR = Path(_env_tsr)
elif (APP_DIR / "TripoSR").exists():
    TRIPOSR_DIR = APP_DIR / "TripoSR"
elif Path("/home/antigravity/TripoSR").exists():
    TRIPOSR_DIR = Path("/home/antigravity/TripoSR")
else:
    TRIPOSR_DIR = APP_DIR / "TripoSR"

EXAMPLES_DIR = TRIPOSR_DIR / "examples"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

# Cross-platform CPU fallback shim if torchmcubes C++/CUDA extension is not installed
try:
    import torchmcubes  # noqa: F401
except ImportError:
    from skimage.measure import marching_cubes as _sk_mc

    _shim = types.ModuleType("torchmcubes")

    def _marching_cubes_shim(volume: torch.Tensor, isovalue: float = 0.0):
        vol = volume.detach().cpu().numpy().astype(np.float32)
        verts, faces, _, _ = _sk_mc(vol, level=float(isovalue))
        verts_zyx = np.ascontiguousarray(verts[:, [2, 1, 0]], dtype=np.float32)
        faces_ccw = np.ascontiguousarray(faces[:, [0, 2, 1]], dtype=np.int64)
        return torch.from_numpy(verts_zyx), torch.from_numpy(faces_ccw)

    _shim.marching_cubes = _marching_cubes_shim
    sys.modules["torchmcubes"] = _shim

TSR = None
remove_background = None
resize_foreground = None
if TRIPOSR_DIR.exists():
    sys.path.insert(0, str(TRIPOSR_DIR))
    from tsr.system import TSR as _TSR  # noqa: E402
    from tsr.utils import remove_background as _rmbg, resize_foreground as _resfg  # noqa: E402

    TSR = _TSR
    remove_background = _rmbg
    resize_foreground = _resfg

app = FastAPI(title="TripoSR & Hunyuan3D-2 Multi-Engine 3D Studio")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _detect_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# Runtime secrets / config kept in memory only (never written to disk or logged)
runtime_config: Dict[str, str] = {
    "tripo_api_key": os.environ.get("TRIPO_API_KEY", "").strip(),
    "tripo_model_version": os.environ.get("TRIPO_MODEL_VERSION", "v2.5-20250123").strip(),
    "hf_token": os.environ.get("HF_TOKEN", "").strip(),
    "hunyuan_space": os.environ.get("HUNYUAN_SPACE", "tencent/Hunyuan3D-2").strip(),
}

engine_state: Dict[str, Any] = {
    "model": None,
    "rembg_session": None,
    "ready": False,
    "loading": bool(TSR is not None),
    "error": None if TSR is not None else "Local TripoSR repo not cloned (cloud engines still work)",
    "device": _detect_device(),
    "load_time_sec": None,
}
inference_lock = threading.Lock()
jobs: Dict[str, Dict[str, Any]] = {}


def load_triposr_model() -> None:
    if TSR is None:
        return
    t0 = time.time()
    try:
        model = TSR.from_pretrained(
            "stabilityai/TripoSR",
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        model.renderer.set_chunk_size(8192 if engine_state["device"] == "cuda" else 4096)
        model.to(engine_state["device"])
        engine_state["model"] = model
        engine_state["ready"] = True
        engine_state["loading"] = False
        engine_state["load_time_sec"] = round(time.time() - t0, 2)
        print(f"[TripoSR] Ready on {engine_state['device']} in {engine_state['load_time_sec']}s", flush=True)
    except Exception as exc:
        engine_state["loading"] = False
        engine_state["error"] = str(exc)
        print(f"[TripoSR] Load failed: {exc}", flush=True)


def get_rembg_session():
    if engine_state["rembg_session"] is None:
        import rembg

        engine_state["rembg_session"] = rembg.new_session("u2net")
    return engine_state["rembg_session"]


def has_meaningful_alpha(img: Image.Image) -> bool:
    if img.mode != "RGBA":
        return False
    alpha = np.array(img.getchannel("A"))
    transparent_ratio = float(np.mean(alpha < 240))
    return 0.03 < transparent_ratio < 0.98


def normalize_mesh_yup(mesh: trimesh.Trimesh, from_zup: bool = True) -> trimesh.Trimesh:
    verts = np.asarray(mesh.vertices, dtype=np.float32).copy()
    if from_zup:
        v_yup = np.empty_like(verts)
        v_yup[:, 0] = verts[:, 1]
        v_yup[:, 1] = verts[:, 2]
        v_yup[:, 2] = verts[:, 0]
    else:
        v_yup = verts

    vmin = v_yup.min(axis=0)
    vmax = v_yup.max(axis=0)
    extents = vmax - vmin
    max_dim = float(max(extents.max(), 1e-5))
    scale = 2.0 / max_dim
    cx = float((vmin[0] + vmax[0]) * 0.5)
    cz = float((vmin[2] + vmax[2]) * 0.5)
    v_yup[:, 0] = (v_yup[:, 0] - cx) * scale
    v_yup[:, 1] = (v_yup[:, 1] - float(vmin[1])) * scale
    v_yup[:, 2] = (v_yup[:, 2] - cz) * scale

    mesh.vertices = v_yup
    return mesh


def extract_mesh_texture(mesh: trimesh.Trimesh) -> Optional[Image.Image]:
    vis = getattr(mesh, "visual", None)
    if vis is None:
        return None
    mat = getattr(vis, "material", None)
    if mat is not None:
        for attr in ("baseColorTexture", "image"):
            tex = getattr(mat, attr, None)
            if isinstance(tex, Image.Image):
                return tex.convert("RGB")
    return None


def write_meshbin_v2(mesh: trimesh.Trimesh, bin_path: Path, tex_path: Optional[Path] = None) -> bool:
    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    norms = np.ascontiguousarray(mesh.vertex_normals, dtype=np.float32)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32)

    if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        vc = np.asarray(mesh.visual.vertex_colors, dtype=np.float32)
        if vc.ndim == 2 and vc.shape[0] == len(verts) and vc.shape[1] >= 3:
            vc3 = vc[:, :3]
            if vc3.max() > 1.0:
                vc3 = vc3 / 255.0
            cols = np.ascontiguousarray(vc3, dtype=np.float32)
        else:
            cols = np.full((len(verts), 3), 0.85, dtype=np.float32)
    else:
        cols = np.full((len(verts), 3), 0.85, dtype=np.float32)

    tex_img = extract_mesh_texture(mesh)
    has_uv = 0
    uvs = np.zeros((len(verts), 2), dtype=np.float32)
    if (
        tex_img is not None
        and tex_path is not None
        and hasattr(mesh.visual, "uv")
        and mesh.visual.uv is not None
        and len(mesh.visual.uv) == len(verts)
    ):
        uvs = np.ascontiguousarray(mesh.visual.uv, dtype=np.float32)
        tex_img.save(str(tex_path))
        has_uv = 1

    # MBN2 header: 4B magic + uint32 vCount + uint32 iCount + uint32 hasUV
    header = b"MBN2" + struct.pack("<III", len(verts), len(faces) * 3, has_uv)
    with open(bin_path, "wb") as f:
        f.write(header)
        f.write(verts.tobytes())
        f.write(norms.tobytes())
        f.write(cols.tobytes())
        if has_uv:
            f.write(uvs.tobytes())
        f.write(faces.tobytes())
    return bool(has_uv)


def save_model_artifacts(
    model_id: str,
    title: str,
    engine_label: str,
    mesh: trimesh.Trimesh,
    preview_img: Optional[Image.Image],
    elapsed_sec: float,
    resolution: int,
    source_glb_path: Optional[Path] = None,
) -> Dict[str, Any]:
    glb_path = OUTPUT_DIR / f"{model_id}.glb"
    obj_path = OUTPUT_DIR / f"{model_id}.obj"
    bin_path = OUTPUT_DIR / f"{model_id}.meshbin"
    tex_path = OUTPUT_DIR / f"{model_id}_tex.png"
    thumb_path = OUTPUT_DIR / f"{model_id}_input.png"
    meta_path = OUTPUT_DIR / f"{model_id}.json"

    # Keep original PBR GLB intact when produced by Tripo API or Hunyuan3D-2!
    if source_glb_path is not None and source_glb_path.exists():
        shutil.copyfile(source_glb_path, glb_path)
    else:
        mesh.export(str(glb_path))

    try:
        mesh.export(str(obj_path))
    except Exception:
        pass

    has_tex = write_meshbin_v2(mesh, bin_path, tex_path)

    if preview_img is not None:
        preview_img.save(str(thumb_path))
    else:
        # Generate clean placeholder badge image for text-to-3D
        ph = Image.new("RGB", (256, 256), (24, 28, 38))
        ph.save(str(thumb_path))

    ext = mesh.extents
    meta = {
        "id": model_id,
        "title": title,
        "engine": engine_label,
        "verts": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "resolution": resolution,
        "elapsed_sec": round(elapsed_sec, 1),
        "bounds_cm": [int(round(ext[0] * 50)), int(round(ext[1] * 50)), int(round(ext[2] * 50))],
        "glb_url": f"/outputs/{model_id}.glb",
        "obj_url": f"/outputs/{model_id}.obj" if obj_path.exists() else f"/outputs/{model_id}.glb",
        "meshbin_url": f"/outputs/{model_id}.meshbin",
        "tex_url": f"/outputs/{model_id}_tex.png" if has_tex else None,
        "thumb_url": f"/outputs/{model_id}_input.png",
        "created_at": time.time(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_glb_as_single_mesh(glb_path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(glb_path))
    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        if not geoms:
            raise RuntimeError("Downloaded GLB contained no mesh geometry")
        mesh = trimesh.util.concatenate(geoms) if len(geoms) > 1 else geoms[0]
    else:
        mesh = loaded
    return normalize_mesh_yup(mesh, from_zup=False)


def preprocess_image(raw_img: Image.Image, do_remove_bg: bool, fg_ratio: float) -> Image.Image:
    img = raw_img.convert("RGBA")
    max_side = max(img.size)
    if max_side > 1024:
        scale = 1024.0 / max_side
        img = img.resize(
            (max(1, int(img.width * scale)), max(1, int(img.height * scale))),
            Image.Resampling.LANCZOS,
        )

    if do_remove_bg and remove_background is not None and not has_meaningful_alpha(img):
        img = remove_background(img.convert("RGB"), get_rembg_session())
        img = img.convert("RGBA")

    if resize_foreground is not None and has_meaningful_alpha(img):
        img = resize_foreground(img, fg_ratio)
        arr = np.array(img).astype(np.float32) / 255.0
        arr = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
        return Image.fromarray((arr * 255.0).astype(np.uint8))

    return img.convert("RGB")


# =====================================================================
# ENGINE 1: LOCAL TRIPOSR
# =====================================================================
def run_triposr_engine(job: Dict[str, Any], title: str, raw_img: Image.Image, do_remove_bg: bool, fg_ratio: float, mc_res: int) -> Dict[str, Any]:
    t0 = time.time()
    while engine_state["loading"]:
        job["stage"] = "Loading local TripoSR neural weights..."
        job["progress"] = 8
        time.sleep(0.5)
    if not engine_state["ready"] or engine_state["model"] is None:
        raise RuntimeError(engine_state.get("error") or "Local TripoSR model not ready")

    with inference_lock:
        job["stage"] = "TripoSR 1/3 — Removing background & framing..."
        job["progress"] = 20
        proc_img = preprocess_image(raw_img, do_remove_bg, fg_ratio)

        job["stage"] = "TripoSR 2/3 — Triplane Neural 3D Encoding..."
        job["progress"] = 48
        with torch.no_grad():
            scene_codes = engine_state["model"]([proc_img], device=engine_state["device"])

        job["stage"] = f"TripoSR 3/3 — Marching Cubes ({mc_res}³) & Vertex Color Bake..."
        job["progress"] = 80
        meshes = engine_state["model"].extract_mesh(
            scene_codes,
            has_vertex_color=True,
            resolution=mc_res,
        )
        norm_mesh = normalize_mesh_yup(meshes[0], from_zup=True)
        model_id = f"triposr_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        return save_model_artifacts(model_id, title, "TripoSR Local", norm_mesh, proc_img, time.time() - t0, mc_res)


# =====================================================================
# ENGINE 2: TRIPO OFFICIAL CLOUD API (v2.5 / v3.0 — ULTRA-HD PBR)
# =====================================================================
def run_tripo_api_engine(
    job: Dict[str, Any],
    title: str,
    raw_img: Optional[Image.Image] = None,
    prompt: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    api_key = runtime_config.get("tripo_api_key", "").strip()
    if not api_key:
        raise RuntimeError("TRIPO_API_KEY is not set. Open Settings (top-right) and add your key from platform.tripo3d.ai.")

    base = "https://api.tripo3d.ai/v2/openapi"
    headers = {"Authorization": f"Bearer {api_key}"}
    model_ver = runtime_config.get("tripo_model_version", "v2.5-20250123")

    if raw_img is not None:
        job["stage"] = "Tripo Cloud 1/3 — Uploading image to Tripo API..."
        job["progress"] = 18
        buf = io.BytesIO()
        raw_img.convert("PNG" if raw_img.mode == "RGBA" else "RGB").save(buf, format="PNG")
        buf.seek(0)
        up = requests.post(
            f"{base}/upload",
            headers=headers,
            files={"file": ("input.png", buf, "image/png")},
            timeout=60,
        )
        up_json = up.json()
        if up.status_code != 200 or up_json.get("code") != 0:
            raise RuntimeError(f"Tripo upload failed: {up_json}")
        file_token = up_json["data"]["image_token"]
        payload = {
            "type": "image_to_model",
            "model_version": model_ver,
            "file": {"type": "png", "file_token": file_token},
            "texture": True,
            "pbr": True,
        }
    elif prompt:
        payload = {
            "type": "text_to_model",
            "model_version": model_ver,
            "prompt": prompt,
            "texture": True,
            "pbr": True,
        }
    else:
        raise RuntimeError("Provide either an image or a text prompt.")

    job["stage"] = f"Tripo Cloud 2/3 — Submitting HD PBR job ({model_ver})..."
    job["progress"] = 30
    create_resp = requests.post(
        f"{base}/task",
        headers={**headers, "Content-Type": "application/json"},
        json=payload,
        timeout=60,
    )
    create_json = create_resp.json()
    if create_resp.status_code != 200 or create_json.get("code") != 0:
        raise RuntimeError(f"Tripo task error: {create_json}")
    task_id = create_json["data"]["task_id"]

    # Poll until complete
    glb_url = None
    for _ in range(180):
        poll = requests.get(f"{base}/task/{task_id}", headers=headers, timeout=30).json()
        data = poll.get("data", {})
        st = data.get("status", "running")
        prog = int(data.get("progress", 0) or 0)
        job["progress"] = min(92, max(32, 30 + int(prog * 0.62)))
        job["stage"] = f"Tripo Cloud ({model_ver}) — {st} ({prog}%)..."
        if st == "success":
            out = data.get("output", {})
            glb_url = out.get("pbr_model") or out.get("model") or out.get("base_model")
            break
        if st in ("failed", "cancelled", "banned", "expired"):
            raise RuntimeError(f"Tripo task ended with status: {st}")
        time.sleep(2)

    if not glb_url:
        raise RuntimeError("Tripo task succeeded but returned no GLB URL.")

    job["stage"] = "Tripo Cloud 3/3 — Downloading 4K PBR GLB mesh..."
    job["progress"] = 95
    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as tf:
        r = requests.get(glb_url, timeout=120)
        r.raise_for_status()
        tf.write(r.content)
        tmp_glb = Path(tf.name)

    try:
        mesh = load_glb_as_single_mesh(tmp_glb)
        model_id = f"tripoapi_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        return save_model_artifacts(
            model_id,
            title,
            f"Tripo Cloud ({model_ver})",
            mesh,
            raw_img,
            time.time() - t0,
            256,
            source_glb_path=tmp_glb,
        )
    finally:
        tmp_glb.unlink(missing_ok=True)


# =====================================================================
# ENGINE 3: TENCENT HUNYUAN3D-2 HD (FREE HUGGINGFACE ZEROGPU / GRADIO)
# =====================================================================
def _find_glb_in_gradio_result(obj: Any) -> Optional[Path]:
    if isinstance(obj, str) and obj.lower().endswith((".glb", ".obj")) and Path(obj).exists():
        return Path(obj)
    if isinstance(obj, dict):
        for k in ("value", "path", "name", "url"):
            v = obj.get(k)
            if isinstance(v, str) and v.lower().endswith((".glb", ".obj")) and Path(v).exists():
                return Path(v)
        for v in obj.values():
            found = _find_glb_in_gradio_result(v)
            if found:
                return found
    if isinstance(obj, (list, tuple)):
        for it in obj:
            found = _find_glb_in_gradio_result(it)
            if found:
                return found
    return None


def run_hunyuan3d_engine(
    job: Dict[str, Any],
    title: str,
    raw_img: Optional[Image.Image] = None,
    prompt: Optional[str] = None,
    do_remove_bg: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    try:
        from gradio_client import Client, handle_file
    except ImportError as exc:
        raise RuntimeError("gradio_client is not installed. Run: pip install gradio_client") from exc

    space = runtime_config.get("hunyuan_space", "tencent/Hunyuan3D-2").strip() or "tencent/Hunyuan3D-2"
    hf_tok = runtime_config.get("hf_token", "").strip() or None

    job["stage"] = f"Hunyuan3D-2 — Connecting to {space}..."
    job["progress"] = 18
    client = Client(space, hf_token=hf_tok)

    tmp_img = None
    if raw_img is not None:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            raw_img.save(tf.name, format="PNG")
            tmp_img = Path(tf.name)

    try:
        job["stage"] = "Hunyuan3D-2 — Generating HD geometry & PBR UV texture on GPU..."
        job["progress"] = 52
        kwargs: Dict[str, Any] = {
            "caption": prompt or "",
            "steps": 30,
            "guidance_scale": 5.5,
            "seed": int(time.time()) % 100000,
            "octree_resolution": "256",
            "check_box_rembg": bool(do_remove_bg),
        }
        if tmp_img is not None:
            kwargs["image"] = handle_file(str(tmp_img))

        try:
            result = client.predict(api_name="/generation_all", **kwargs)
        except Exception:
            # Fallback to shape-only endpoint if paint quota or space schema differs
            result = client.predict(api_name="/shape_generation", **kwargs)

        glb_file = _find_glb_in_gradio_result(result)
        if glb_file is None:
            raise RuntimeError(f"Hunyuan3D-2 did not return a local GLB file (raw result: {str(result)[:220]})")

        job["stage"] = "Hunyuan3D-2 — Unpacking HD textured GLB mesh..."
        job["progress"] = 92
        mesh = load_glb_as_single_mesh(glb_file)
        model_id = f"hunyuan_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        return save_model_artifacts(
            model_id,
            title,
            "Hunyuan3D-2 HD",
            mesh,
            raw_img,
            time.time() - t0,
            256,
            source_glb_path=glb_file,
        )
    finally:
        if tmp_img is not None:
            tmp_img.unlink(missing_ok=True)


def run_job_dispatch(
    job_id: str,
    engine: str,
    title: str,
    raw_img: Optional[Image.Image] = None,
    prompt: Optional[str] = None,
    do_remove_bg: bool = True,
    fg_ratio: float = 0.85,
    mc_res: int = 160,
) -> None:
    job = jobs[job_id]
    try:
        job["status"] = "running"
        if engine == "tripo_api":
            meta = run_tripo_api_engine(job, title, raw_img=raw_img, prompt=prompt)
        elif engine == "hunyuan3d":
            meta = run_hunyuan3d_engine(job, title, raw_img=raw_img, prompt=prompt, do_remove_bg=do_remove_bg)
        else:
            if raw_img is None:
                raise RuntimeError("TripoSR Local requires an image or sketch. Choose Tripo API or Hunyuan3D-2 for Text-to-3D.")
            meta = run_triposr_engine(job, title, raw_img, do_remove_bg, fg_ratio, mc_res)

        job["status"] = "done"
        job["stage"] = "Complete"
        job["progress"] = 100
        job["elapsed_sec"] = meta["elapsed_sec"]
        job["result"] = meta
    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)
        job["stage"] = f"Error: {exc}"
        print(f"[Job {job_id} ({engine})] Error: {exc}", flush=True)


@app.on_event("startup")
def on_startup():
    threading.Thread(target=load_triposr_model, daemon=True).start()


@app.get("/api/status")
def api_status():
    return {
        "ready": engine_state["ready"],
        "loading": engine_state["loading"],
        "error": engine_state["error"],
        "device": engine_state["device"],
        "model": "TripoSR Local + Hunyuan3D-2 HD + Tripo Cloud API",
        "load_time_sec": engine_state["load_time_sec"],
        "tripo_api_configured": bool(runtime_config["tripo_api_key"]),
        "hf_token_configured": bool(runtime_config["hf_token"]),
        "hunyuan_space": runtime_config["hunyuan_space"],
        "tripo_model_version": runtime_config["tripo_model_version"],
    }


class SettingsReq(BaseModel):
    tripo_api_key: Optional[str] = None
    tripo_model_version: Optional[str] = None
    hf_token: Optional[str] = None
    hunyuan_space: Optional[str] = None


@app.post("/api/settings")
def api_save_settings(req: SettingsReq):
    if req.tripo_api_key is not None:
        runtime_config["tripo_api_key"] = req.tripo_api_key.strip()
    if req.tripo_model_version:
        runtime_config["tripo_model_version"] = req.tripo_model_version.strip()
    if req.hf_token is not None:
        runtime_config["hf_token"] = req.hf_token.strip()
    if req.hunyuan_space:
        runtime_config["hunyuan_space"] = req.hunyuan_space.strip()
    return {
        "ok": True,
        "tripo_api_configured": bool(runtime_config["tripo_api_key"]),
        "hf_token_configured": bool(runtime_config["hf_token"]),
        "hunyuan_space": runtime_config["hunyuan_space"],
        "tripo_model_version": runtime_config["tripo_model_version"],
    }


@app.get("/api/examples")
def api_examples():
    allowed = [
        ("chair.png", "Vintage Armchair"),
        ("robot.png", "Retro Robot"),
        ("hamburger.png", "Gourmet Burger"),
        ("poly_fox.png", "Low-Poly Fox"),
        ("iso_house.png", "Isometric Cottage"),
        ("horse.png", "Galloping Horse"),
        ("teapot.png", "Ceramic Teapot"),
        ("unicorn.png", "Fantasy Unicorn"),
        ("flamingo.png", "Pink Flamingo"),
        ("tiger_girl.png", "Stylized Character"),
        ("police_woman.png", "Action Figure"),
        ("marble.png", "Marble Bust"),
    ]
    out = []
    for fname, label in allowed:
        if (EXAMPLES_DIR / fname).exists():
            out.append({"name": fname, "label": label, "url": f"/examples/{fname}"})
    return {"examples": out}


@app.get("/api/models")
def api_models():
    items = []
    for p in OUTPUT_DIR.glob("*.json"):
        try:
            items.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    items.sort(key=lambda x: x.get("created_at", 0), reverse=True)
    return {"models": items}


@app.post("/api/generate/image")
async def api_generate_image(
    file: UploadFile = File(...),
    engine: str = Form("triposr"),
    remove_bg: bool = Form(True),
    foreground_ratio: float = Form(0.85),
    mc_resolution: int = Form(160),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file uploaded")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}")

    mc_res = max(96, min(256, int(mc_resolution)))
    fg = max(0.5, min(0.95, float(foreground_ratio)))
    title = Path(file.filename or "Uploaded 3D Model").stem.replace("_", " ").replace("-", " ").title()

    job_id = uuid.uuid4().hex[:10]
    jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "stage": f"Queued ({engine})...",
        "progress": 5,
        "elapsed_sec": 0.0,
        "result": None,
        "error": None,
    }
    threading.Thread(
        target=run_job_dispatch,
        args=(job_id, engine, title, img, None, remove_bg, fg, mc_res),
        daemon=True,
    ).start()
    return {"job_id": job_id}


class TextReq(BaseModel):
    prompt: str
    engine: str = "tripo_api"


@app.post("/api/generate/text")
def api_generate_text(req: TextReq):
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    title = " ".join(prompt.split()[:4]).title()
    job_id = uuid.uuid4().hex[:10]
    jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "stage": f"Queued Text-to-3D ({req.engine})...",
        "progress": 5,
        "elapsed_sec": 0.0,
        "result": None,
        "error": None,
    }
    threading.Thread(
        target=run_job_dispatch,
        args=(job_id, req.engine, title, None, prompt, True, 0.85, 256),
        daemon=True,
    ).start()
    return {"job_id": job_id}


class ExampleReq(BaseModel):
    name: str
    engine: str = "triposr"
    mc_resolution: int = 160
    foreground_ratio: float = 0.85


@app.post("/api/generate/example")
def api_generate_example(req: ExampleReq):
    safe_name = os.path.basename(req.name)
    img_path = EXAMPLES_DIR / safe_name
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Example image not found")
    img = Image.open(img_path)
    img.load()
    mc_res = max(96, min(256, int(req.mc_resolution)))
    fg = max(0.5, min(0.95, float(req.foreground_ratio)))
    title = Path(safe_name).stem.replace("_", " ").title()

    job_id = uuid.uuid4().hex[:10]
    jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "stage": f"Queued ({req.engine})...",
        "progress": 5,
        "elapsed_sec": 0.0,
        "result": None,
        "error": None,
    }
    threading.Thread(
        target=run_job_dispatch,
        args=(job_id, req.engine, title, img, None, True, fg, mc_res),
        daemon=True,
    ).start()
    return {"job_id": job_id}


class SketchReq(BaseModel):
    data_url: str
    engine: str = "triposr"
    title: str = "Sketch 3D Model"
    mc_resolution: int = 160


@app.post("/api/generate/sketch")
def api_generate_sketch(req: SketchReq):
    if "," not in req.data_url:
        raise HTTPException(status_code=400, detail="Invalid data URL")
    b64 = req.data_url.split(",", 1)[1]
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw))
    img.load()
    mc_res = max(96, min(256, int(req.mc_resolution)))

    job_id = uuid.uuid4().hex[:10]
    jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "stage": f"Queued Sketch-to-3D ({req.engine})...",
        "progress": 5,
        "elapsed_sec": 0.0,
        "result": None,
        "error": None,
    }
    threading.Thread(
        target=run_job_dispatch,
        args=(job_id, req.engine, req.title or "Sketch 3D Model", img, None, False, 0.85, mc_res),
        daemon=True,
    ).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
if EXAMPLES_DIR.exists():
    app.mount("/examples", StaticFiles(directory=str(EXAMPLES_DIR)), name="examples")


@app.get("/", response_class=HTMLResponse)
def index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>TripoSR Studio UI not found</h1>")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))
