from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import uvicorn
import os
import sys
import subprocess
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
ONNX_MODEL = None  # lazy-loaded ultralytics.YOLO instance for ONNX fallback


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


def _recent_files(n: int = 10):
    # return most recent filenames in DATASETS (not full paths)
    files = [p for p in DATASETS.iterdir() if p.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.name for p in files[:n]]


def _ensure_onnx_model_loaded():
    global ONNX_MODEL
    if ONNX_MODEL is not None:
        return True
    model_path = BASE / 'model' / 'model.onnx'
    if not model_path.exists():
        return False
    try:
        # lazy import to avoid hard dependency at startup
        from ultralytics import YOLO
        # Force CPU device to avoid GPU/onnxruntime-gpu auto-install attempts
        # and explicitly assume detection task for stability
        print(f"Loading {model_path} for ONNX Runtime inference (forcing CPU if available)...")
        ONNX_MODEL = YOLO(str(model_path), task='detect')
        # attempt to force CPU execution backend if supported by this YOLO object
        try:
            ONNX_MODEL.to('cpu')
        except Exception:
            pass
        return True
    except Exception as e:
        print('Failed to load ONNX model via ultralytics:', e)
        ONNX_MODEL = None
        return False


def _onnx_predict_from_pil(img: Image.Image, conf_thresh: float = 0.25):
    """Run inference via ultralytics.YOLO loaded with ONNX backend. Returns list of Prediction dicts."""
    try:
        loaded = _ensure_onnx_model_loaded()
        if not loaded or ONNX_MODEL is None:
            return []
        # ultralytics accepts PIL images directly
        results = ONNX_MODEL.predict(source=img, conf=conf_thresh, verbose=False)
        # results may be a list-like; take first
        res0 = results[0]
        preds = []
        # get class names mapping
        names = getattr(ONNX_MODEL, 'names', None) or {}
        # iterate boxes
        boxes = getattr(res0, 'boxes', None)
        if boxes is None:
            return []
        for b in boxes:
            try:
                xyxy = getattr(b, 'xyxy', None)
                if xyxy is None:
                    continue
                coords = xyxy.cpu().numpy().tolist()[0]
                conf = float(getattr(b, 'conf', 0.0).cpu().numpy().tolist()[0]) if getattr(b, 'conf', None) is not None else 0.0
                cls = int(getattr(b, 'cls', 0).cpu().numpy().tolist()[0]) if getattr(b, 'cls', None) is not None else 0
                label = names.get(cls, str(cls)) if isinstance(names, dict) else str(cls)
                preds.append({
                    'label': label,
                    'confidence': conf,
                    'bbox': [float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])]
                })
            except Exception:
                continue
        return preds
    except Exception as e:
        print('ONNX predict failed:', e)
        return []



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
async def upload_image(file: UploadFile = File(...), conf: float = 0.25, debug: bool = False):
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

    # run prediction if model exists (try ONNX fallback)
    predictions = []
    diagnostics = {}
    try:
        img = Image.open(io.BytesIO(content)).convert('RGB')
        predictions = _onnx_predict_from_pil(img, conf_thresh=conf)
        if debug:
            diagnostics['num_predictions'] = len(predictions)
            diagnostics['conf_threshold'] = conf
    except Exception as e:
        print('Prediction failed in upload:', e)

    # Return filename only (datasets folder is NOT served over HTTP)
    out = {"saved": True, "filename": filename, "predictions": predictions}
    if debug:
        out['diagnostics'] = diagnostics
    return out


@api.post('/predict')
async def predict_image(file: UploadFile = File(...), conf: float = 0.25, debug: bool = False):
    filename = Path(file.filename).name
    ext = filename.split('.')[-1].lower() if '.' in filename else ''
    if not _is_supported_ext(ext):
        return {"predictions": []}
    content = await file.read()
    ok = await _validate_image_bytes(content)
    if not ok:
        return {"predictions": []}

    predictions = []
    diagnostics = {}
    try:
        img = Image.open(io.BytesIO(content)).convert('RGB')
        predictions = _onnx_predict_from_pil(img, conf_thresh=conf)
        if debug:
            diagnostics['num_predictions'] = len(predictions)
            diagnostics['conf_threshold'] = conf
    except Exception as e:
        print('Prediction failed:', e)

    out = {"predictions": predictions}
    if debug:
        out['diagnostics'] = diagnostics
    return out


@api.get('/recent')
def recent_files(n: int = 10):
    """Return most recent filenames saved via /api/upload (default n=10)"""
    return {"files": _recent_files(n)}


@api.post('/convert')
async def convert_model_endpoint(model_path: str, format: str = "tflite", quantize: str = "float16"):
    # wrapper to scripts/convert_model.py - runs a local conversion
    p = BASE / 'scripts' / 'convert_model.py'
    if not p.exists():
        raise HTTPException(status_code=404, detail='conversion script not found')
    cmd = [sys.executable, str(p), '--model', model_path, '--out', str(BASE / 'model'), '--format', format, '--quantize', quantize]
    rc = subprocess.call(cmd)
    return {"status": "ok" if rc == 0 else "failed", "rc": rc}


@api.post('/convert_onnx')
async def convert_onnx_endpoint(quantize: str = "float16", calib_images: str = None):
    """Convert `docker/api/model/model.onnx` -> TFLite using `scripts/convert_onnx_to_tflite.py`.
    Runs locally and returns the expected output path. Requires TensorFlow and onnx2tf to be installed.
    """
    p = BASE / 'scripts' / 'convert_onnx_to_tflite.py'
    onnx_path = BASE / 'model' / 'model.onnx'
    if not p.exists():
        raise HTTPException(status_code=404, detail='conversion script not found')
    if not onnx_path.exists():
        raise HTTPException(status_code=404, detail='ONNX model not found at docker/api/model/model.onnx')
    cmd = [sys.executable, str(p), '--onnx', str(onnx_path), '--out', str(BASE / 'model'), '--quantize', quantize]
    if calib_images:
        cmd += ['--calib_images', calib_images]
    rc = subprocess.call(cmd)
    out_name = 'model_float16.tflite' if quantize == 'float16' else ('model_int8.tflite' if quantize == 'int8' else 'model.tflite')
    return {"status": "ok" if rc == 0 else "failed", "rc": rc, "output": str(BASE / 'model' / out_name)}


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
