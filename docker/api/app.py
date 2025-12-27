from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import uvicorn
import os
from datetime import datetime
import io
import json

from fastapi import APIRouter

api = APIRouter(prefix="/api")

app = FastAPI(title="Facedia API (demo)")

BASE = Path(__file__).parent
DATASETS = BASE / "datasets"
DATASETS.mkdir(parents=True, exist_ok=True)

# Simple model placeholder (support TFLite runtime if available)
MODEL_PATH = os.environ.get('MODEL_PATH', '')
TFLITE_AVAILABLE = False
try:
    import tflite_runtime.interpreter as tflite
    TFLITE_AVAILABLE = True
except Exception:
    try:
        import tensorflow as tf
        TFLITE_AVAILABLE = True
    except Exception:
        TFLITE_AVAILABLE = False

MODEL = None


def load_tflite_model(path: str):
    if not path:
        return None
    if TFLITE_AVAILABLE:
        try:
            # Try tflite-runtime first
            if 'tflite_runtime' in globals():
                interp = tflite.Interpreter(model_path=path)
            else:
                interp = tf.lite.Interpreter(model_path=path)
            interp.allocate_tensors()
            return interp
        except Exception as e:
            print('Failed to load tflite model:', e)
            return None
    return None


# Load model at startup if provided
if MODEL_PATH:
    MODEL = load_tflite_model(MODEL_PATH)


class Prediction(BaseModel):
    label: str
    confidence: float
    bbox: list  # [x_min, y_min, x_max, y_max] in pixels


@api.get('/wakeup')
def wakeup():
    return {"status": "wakeup", "time": datetime.utcnow().isoformat()}


@api.get('/health')
def health():
    return {"status": "ok", "model": MODEL_PATH or None}


def _is_supported_ext(ext: str) -> bool:
    return ext.lower() in ("jpg", "jpeg", "png", "bmp", "webp")


async def _validate_image_bytes(content: bytes) -> bool:
    try:
        img = Image.open(io.BytesIO(content))
        img.verify()
        return True
    except Exception:
        return False


def _safe_save(content: bytes, ext: str) -> str:
    ts = datetime.utcnow().strftime('%Y%m%d%H%M%S%f')
    # ensure unique by adding short counter if file exists
    dest = DATASETS / f"{ts}.{ext}"
    i = 0
    while dest.exists():
        i += 1
        dest = DATASETS / f"{ts}_{i}.{ext}"
    with open(dest, 'wb') as f:
        f.write(content)
    # return filename only (do not expose full filesystem path)
    return dest.name


@api.post('/upload')
async def upload_image(file: UploadFile = File(...)):
    filename = Path(file.filename).name
    ext = filename.split('.')[-1].lower() if '.' in filename else ''
    if not _is_supported_ext(ext):
        # return empty predictions as per backend note
        return {"saved": False, "predictions": []}

    content = await file.read()
    ok = await _validate_image_bytes(content)
    if not ok:
        return {"saved": False, "predictions": []}

    filename = _safe_save(content, ext)

    # run prediction if model exists (placeholder)
    predictions = []
    # TODO: implement inference when model is available

    # Return filename only (datasets folder is NOT served over HTTP)
    return {"saved": True, "filename": filename, "predictions": predictions}


@api.post('/predict')
async def predict_image(file: UploadFile = File(...)):
    filename = Path(file.filename).name
    ext = filename.split('.')[-1].lower() if '.' in filename else ''
    if not _is_supported_ext(ext):
        return {"predictions": []}
    content = await file.read()
    ok = await _validate_image_bytes(content)
    if not ok:
        return {"predictions": []}

    predictions = []
    return {"predictions": predictions}


@api.post('/convert')
async def convert_model_endpoint(model_path: str, format: str = "tflite", quantize: str = "float16"):
    # wrapper to scripts/convert_model.py - runs a local conversion
    p = BASE / 'scripts' / 'convert_model.py'
    if not p.exists():
        raise HTTPException(status_code=404, detail='conversion script not found')
    cmd = [sys.executable, str(p), '--model', model_path, '--out', str(BASE / 'model'), '--format', format, '--quantize', quantize]
    rc = subprocess.call(cmd)
    return {"status": "ok" if rc == 0 else "failed", "rc": rc}


# include router
app.include_router(api)


if __name__ == "__main__":
    uvicorn.run(app, host='0.0.0.0', port=8000)


@app.post("/convert_model")
def convert_model(model_path: str, format: str = "tflite", quantize: str = "float16"):
    """Try to export the model (requires ultralytics/yolo installed).
    This endpoint is a simple wrapper for conversion scripts (for local use only).
    """
    # simple wrapper - actual conversion provided in scripts/convert_model.py
    return {"status": "not_implemented", "model_path": model_path}


if __name__ == "__main__":
    uvicorn.run(app, host='0.0.0.0', port=8000)
