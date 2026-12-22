"""FastAPI backend for PlantVillage AI.

Run from the project root:   uvicorn backend.main:app --reload --port 8000
Docs (auto-generated):       http://localhost:8000/docs
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets "import predictor" work from any directory

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from predictor import ROOT, Predictor, load_image, parse_class_name

ASSETS = ("training_curves.png", "confusion_matrix.png")   # the only files /api/model-assets will serve
ALLOWED_EXT = {".jpg", ".jpeg", ".png"}

app = FastAPI(title="PlantVillage AI API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],   # Vite dev server
    allow_methods=["*"], allow_headers=["*"],
)

_predictor: Predictor | None = None


def get_predictor() -> Predictor:
    """Load the model once, on first use, and reuse it for every request."""
    global _predictor
    if _predictor is None:
        try:
            _predictor = Predictor()
        except FileNotFoundError:
            raise HTTPException(503, "Model files are missing. Copy plant_model.pth and class_names.json into the models/ folder.")
    return _predictor


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": _predictor is not None, "model_present": (ROOT / "models" / "plant_model.pth").exists()}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if Path(file.filename or "").suffix.lower() not in ALLOWED_EXT:
        raise HTTPException(415, "Please upload a JPG, JPEG or PNG image.")
    predictor = get_predictor()
    try:
        img = load_image(await file.read())              # validates size, format and corruption
    except ValueError as e:
        raise HTTPException(400, str(e))
    result = await run_in_threadpool(predictor.predict, img)   # CPU work stays off the event loop
    return {"filename": file.filename, **result}


@app.get("/api/model-info")
def model_info():
    p = get_predictor()
    return {
        "num_classes": len(p.class_names),
        "parameters": p.num_params,
        "metrics": p.metrics,
        "classes": [dict(zip(("plant", "disease", "healthy"), parse_class_name(c))) for c in p.class_names],
        "assets": [a for a in ASSETS if (ROOT / "models" / a).exists()],
    }


@app.get("/api/model-assets/{name}")
def model_asset(name: str):
    if name not in ASSETS or not (ROOT / "models" / name).exists():
        raise HTTPException(404, "Not found")
    return FileResponse(ROOT / "models" / name)


# After `npm run build`, FastAPI also serves the website, so one server runs everything.
DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")
