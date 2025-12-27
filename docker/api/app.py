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

app = FastAPI(title="Facedia API (demo)")

BASE = Path(__file__).parent
DATASETS = BASE / "datasets"
DATASETS.mkdir(parents=True, exist_ok=True)

# Simple model placeholder
MODEL_PATH = os.environ.get('MODEL_PATH', '')
MODEL_LOADED = False
# Implement load_model() to actually load a tflite/torch model when available

def load_model(path: str):
    # placeholder
    return None


class Prediction(BaseModel):
    label: str
    confidence: float
    bbox: list  # [x_min, y_min, x_max, y_max] in pixels


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH or None}


@app.post("/upload_image")
async def upload_image(file: UploadFile = File(...)):
    # validate filename extension
    filename = Path(file.filename).name
    ext = filename.split('.')[-1].lower() if '.' in filename else ''
    if ext not in ("jpg", "jpeg", "png", "bmp", "webp"):  # supported
        return JSONResponse(content={"saved": False, "reason": "unsupported_format", "predictions": []}, status_code=400)

    # read bytes and validate image
    content = await file.read()
    try:
        img = Image.open(io.BytesIO(content))
        img.verify()
    except (UnidentifiedImageError, Exception) as e:
        return JSONResponse(content={"saved": False, "reason": "invalid_image", "predictions": []}, status_code=400)

    # generate safe filename: YYYYMMDDHHMMSSffffff.ext (no dashes)
    ts = datetime.utcnow().strftime('%Y%m%d%H%M%S%f')
    dest_name = f"{ts}.{ext}"
    dest = DATASETS / dest_name

    # save the file
    with open(dest, 'wb') as f:
        f.write(content)

    # perform prediction (placeholder until model available)
    preds = []
    # if a model exists, perform inference and fill preds with label/conf/bbox

    return {"saved": True, "path": str(dest), "predictions": preds}


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    # identical validation to /upload_image, but don't necessarily save
    filename = Path(file.filename).name
    ext = filename.split('.')[-1].lower() if '.' in filename else ''
    if ext not in ("jpg", "jpeg", "png", "bmp", "webp"):
        return JSONResponse(content={"predictions": []}, status_code=400)
    content = await file.read()
    try:
        img = Image.open(io.BytesIO(content))
        img.verify()
    except (UnidentifiedImageError, Exception):
        return JSONResponse(content={"predictions": []})

    # If model loaded, run inference path; currently return empty
    preds = []
    return {"predictions": preds}


@app.post("/convert_model")
def convert_model(model_path: str, format: str = "tflite", quantize: str = "float16"):
    """Try to export the model (requires ultralytics/yolo installed).
    This endpoint is a simple wrapper for conversion scripts (for local use only).
    """
    # simple wrapper - actual conversion provided in scripts/convert_model.py
    return {"status": "not_implemented", "model_path": model_path}


if __name__ == "__main__":
    uvicorn.run(app, host='0.0.0.0', port=8000)
