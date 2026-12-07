import base64
import io
import json
import os
import struct
import sys
import threading
import time
import types
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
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

# Locate VAST-AI-Research/TripoSR automatically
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
        # TripoSR's MarchingCubeHelper flips [2, 1, 0] after calling marching_cubes,
        # so pre-flip here so unmodified TripoSR produces exact (x, y, z) coordinates.
        verts_zyx = np.ascontiguousarray(verts[:, [2, 1, 0]], dtype=np.float32)
        faces_ccw = np.ascontiguousarray(faces[:, [0, 2, 1]], dtype=np.int64)
        return torch.from_numpy(verts_zyx), torch.from_numpy(faces_ccw)

    _shim.marching_cubes = _marching_cubes_shim
    sys.modules["torchmcubes"] = _shim

if not TRIPOSR_DIR.exists():
    raise RuntimeError(
        f"TripoSR repository not found at {TRIPOSR_DIR}. "
        "Run: git clone https://github.com/VAST-AI-Research/TripoSR.git"
    )

sys.path.insert(0, str(TRIPOSR_DIR))
from tsr.system import TSR  # noqa: E402
from tsr.utils import remove_background, resize_foreground  # noqa: E402

app = FastAPI(title="TripoSR 3D Studio")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


engine_state: Dict[str, Any] = {
    "model": None,
    "rembg_session": None,
    "ready": False,
    "loading": True,
    "error": None,
    "device": _detect_device(),
    "load_time_sec": None,
}
inference_lock = threading.Lock()
jobs: Dict[str, Dict[str, Any]] = {}


def load_triposr_model() -> None:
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
        print(f"[TripoSR] Model ready on {engine_state['device']} in {engine_state['load_time_sec']}s", flush=True)
    except Exception as exc:
        engine_state["loading"] = False
        engine_state["error"] = str(exc)
        print(f"[TripoSR] Failed to load model: {exc}", flush=True)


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


def normalize_mesh_yup(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    verts = np.asarray(mesh.vertices, dtype=np.float32).copy()
    v_yup = np.empty_like(verts)
    v_yup[:, 0] = verts[:, 1]
    v_yup[:, 1] = verts[:, 2]
    v_yup[:, 2] = verts[:, 0]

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

    colors = None
    if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        colors = np.asarray(mesh.visual.vertex_colors)

    return trimesh.Trimesh(
        vertices=v_yup,
        faces=np.asarray(mesh.faces, dtype=np.int64),
        vertex_colors=colors,
        process=False,
    )


def write_meshbin(mesh: trimesh.Trimesh, path: Path) -> None:
    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    norms = np.ascontiguousarray(mesh.vertex_normals, dtype=np.float32)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32)
    if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        vc = np.asarray(mesh.visual.vertex_colors, dtype=np.float32)[:, :3]
        if vc.max() > 1.0:
            vc = vc / 255.0
        cols = np.ascontiguousarray(vc, dtype=np.float32)
    else:
        cols = np.full((len(verts), 3), 0.78, dtype=np.float32)

    header = struct.pack("<II", len(verts), len(faces) * 3)
    with open(path, "wb") as f:
        f.write(header)
        f.write(verts.tobytes())
        f.write(norms.tobytes())
        f.write(cols.tobytes())
        f.write(faces.tobytes())


def save_model_artifacts(
    model_id: str,
    title: str,
    mesh: trimesh.Trimesh,
    preview_img: Image.Image,
    elapsed_sec: float,
    resolution: int,
) -> Dict[str, Any]:
    glb_path = OUTPUT_DIR / f"{model_id}.glb"
    obj_path = OUTPUT_DIR / f"{model_id}.obj"
    bin_path = OUTPUT_DIR / f"{model_id}.meshbin"
    thumb_path = OUTPUT_DIR / f"{model_id}_input.png"
    meta_path = OUTPUT_DIR / f"{model_id}.json"

    mesh.export(str(glb_path))
    mesh.export(str(obj_path))
    write_meshbin(mesh, bin_path)
    preview_img.save(str(thumb_path))

    ext = mesh.extents
    meta = {
        "id": model_id,
        "title": title,
        "verts": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "resolution": resolution,
        "elapsed_sec": round(elapsed_sec, 1),
        "bounds_cm": [int(round(ext[0] * 50)), int(round(ext[1] * 50)), int(round(ext[2] * 50))],
        "glb_url": f"/outputs/{model_id}.glb",
        "obj_url": f"/outputs/{model_id}.obj",
        "meshbin_url": f"/outputs/{model_id}.meshbin",
        "thumb_url": f"/outputs/{model_id}_input.png",
        "created_at": time.time(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def preprocess_image(raw_img: Image.Image, do_remove_bg: bool, fg_ratio: float) -> Image.Image:
    img = raw_img.convert("RGBA")
    max_side = max(img.size)
    if max_side > 1024:
        scale = 1024.0 / max_side
        img = img.resize(
            (max(1, int(img.width * scale)), max(1, int(img.height * scale))),
            Image.Resampling.LANCZOS,
        )

    if do_remove_bg and not has_meaningful_alpha(img):
        img = remove_background(img.convert("RGB"), get_rembg_session())
        img = img.convert("RGBA")

    if has_meaningful_alpha(img):
        img = resize_foreground(img, fg_ratio)
        arr = np.array(img).astype(np.float32) / 255.0
        arr = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
        return Image.fromarray((arr * 255.0).astype(np.uint8))

    return img.convert("RGB")


def run_triposr_job(
    job_id: str,
    title: str,
    raw_img: Image.Image,
    do_remove_bg: bool,
    fg_ratio: float,
    mc_resolution: int,
) -> None:
    t0 = time.time()
    job = jobs[job_id]
    try:
        while engine_state["loading"]:
            job["stage"] = "Loading TripoSR neural weights..."
            job["progress"] = 8
            time.sleep(0.5)

        if not engine_state["ready"] or engine_state["model"] is None:
            raise RuntimeError(engine_state.get("error") or "TripoSR model not ready")

        with inference_lock:
            job["status"] = "running"
            job["stage"] = "Stage 1/3 — Removing background & framing object..."
            job["progress"] = 18
            proc_img = preprocess_image(raw_img, do_remove_bg, fg_ratio)

            job["stage"] = "Stage 2/3 — TripoSR Triplane Neural 3D Encoding..."
            job["progress"] = 46
            with torch.no_grad():
                scene_codes = engine_state["model"]([proc_img], device=engine_state["device"])

            job["stage"] = f"Stage 3/3 — Marching Cubes ({mc_resolution}³) & Vertex Color Bake..."
            job["progress"] = 78
            meshes = engine_state["model"].extract_mesh(
                scene_codes,
                has_vertex_color=True,
                resolution=mc_resolution,
            )
            norm_mesh = normalize_mesh_yup(meshes[0])

            model_id = f"tripo_{int(time.time())}_{uuid.uuid4().hex[:6]}"
            elapsed = time.time() - t0
            meta = save_model_artifacts(model_id, title, norm_mesh, proc_img, elapsed, mc_resolution)

            job["status"] = "done"
            job["stage"] = "Complete"
            job["progress"] = 100
            job["elapsed_sec"] = round(elapsed, 1)
            job["result"] = meta
    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)
        job["stage"] = f"Error: {exc}"
        print(f"[TripoSR Job {job_id}] Error: {exc}", flush=True)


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
        "model": "VAST-AI-Research/TripoSR (MIT)",
        "load_time_sec": engine_state["load_time_sec"],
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
        "stage": "Queued for TripoSR neural inference...",
        "progress": 5,
        "elapsed_sec": 0.0,
        "result": None,
        "error": None,
    }
    threading.Thread(
        target=run_triposr_job,
        args=(job_id, title, img, remove_bg, fg, mc_res),
        daemon=True,
    ).start()
    return {"job_id": job_id}


class ExampleReq(BaseModel):
    name: str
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
        "stage": "Queued for TripoSR neural inference...",
        "progress": 5,
        "elapsed_sec": 0.0,
        "result": None,
        "error": None,
    }
    threading.Thread(
        target=run_triposr_job,
        args=(job_id, title, img, True, fg, mc_res),
        daemon=True,
    ).start()
    return {"job_id": job_id}


class SketchReq(BaseModel):
    data_url: str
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
        "stage": "Queued sketch for TripoSR neural 3D reconstruction...",
        "progress": 5,
        "elapsed_sec": 0.0,
        "result": None,
        "error": None,
    }
    threading.Thread(
        target=run_triposr_job,
        args=(job_id, req.title or "Sketch 3D Model", img, False, 0.85, mc_res),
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
