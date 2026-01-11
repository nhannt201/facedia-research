"""
FaceDia Acne Detection & Classification API

Main application entry point.
Compatible with the original .NET API format.
"""

import os
import io
import uuid
import asyncio
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional
from collections import defaultdict
from contextlib import asynccontextmanager

# Suppress numpy warnings on ARM (Pi 4)
warnings.filterwarnings('ignore', category=UserWarning, module='numpy')

from fastapi import FastAPI, File, UploadFile, HTTPException, Header, Request, Depends
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from .config import get_config, reload_config, AppConfig
from .schemas import (
    DetectAcneResponse, HealthResponse,
    ErrorResponse, ConfigUpdate, ConfigResponse,
    BoxDetail, ClassificationResult, AverageResult
)
from . import models


# =============================================================================
# LABEL MAPPING (matching .NET backend)
# =============================================================================

LABEL_DESCRIPTIONS = {
    "muntrungca": "Mụn trứng cá",
    "mundauden": "Mụn đầu đen",
    "mundautrang": "Mụn đầu trắng",
    "munthit": "Mụn thịt",
    "munmu": "Mụn mủ",
    "muncam_munbanhon": "Mụn cám/Mụn bã nhờn",
    "munnotnang_munboc": "Mụn nốt nang/Mụn bọc",
    "mundinhraw_daudinh": "Mụn đỉnh râu/Đầu đỉnh",
    "n_lochanlong": "Lỗ chân lông",
}

def get_label_description(label_type: str) -> str:
    """Get human-readable description for label type."""
    return LABEL_DESCRIPTIONS.get(label_type.lower(), "Loại mụn khác")


# =============================================================================
# APPLICATION LIFECYCLE
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown events."""
    config = get_config()
    
    print("=" * 60)
    print("FaceDia API Starting...")
    print("=" * 60)
    
    # Load detection model
    print("\n[Startup] Loading detection model...")
    detection_loaded = models.load_detection_model(config.detection.model_path)
    if not detection_loaded:
        print("[Warning] Detection model not loaded - detection will be unavailable")
    
    # Load classification model
    print("\n[Startup] Loading classification model...")
    classification_loaded = models.load_classification_model(
        config.classification.model_path,
        config.classification.metadata_path
    )
    if not classification_loaded:
        print("[Warning] Classification model not loaded - classification will be unavailable")
    
    # Load chat model (GGUF)
    print("\n[Startup] Preloading chat model (GGUF)...")
    try:
        from .chat import get_model
        chat_model = get_model()
        print("[Startup] ✓ Chat model loaded successfully")
    except Exception as e:
        print(f"[Warning] Chat model not loaded: {e}")
    
    # Create storage directory
    Path(config.storage.images_dir).mkdir(parents=True, exist_ok=True)
    
    # Warmup models
    models.warmup_models()
    
    print("\n" + "=" * 60)
    print(f"FaceDia API Ready at http://{config.host}:{config.port}")
    print(f"  - Detection: {'✓' if detection_loaded else '✗'}")
    print(f"  - Classification: {'✓' if classification_loaded else '✗'}")
    print(f"  - Chat (GGUF): ✓")
    print("=" * 60 + "\n")
    
    yield
    
    # Cleanup on shutdown
    print("FaceDia API Shutting down...")


# =============================================================================
# FASTAPI APP
# =============================================================================

app = FastAPI(
    title="FaceDia Acne Detection API",
    description="API nhận diện và phân loại mụn da sử dụng AI",
    version="2.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# AUTHENTICATION
# =============================================================================

# Admin API key for sensitive operations (config, etc.)
ADMIN_API_KEY = os.environ.get("ADMIN_API_KEY", "FaceDiaAdminKey2026SecureAccess")


def verify_api_key(authorization: Optional[str] = Header(None)) -> bool:
    """Verify API key from Authorization header (public routes)."""
    config = get_config()
    # Accept both public API key and admin key for public routes
    if authorization not in [config.api_key, ADMIN_API_KEY]:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized - Invalid API key"
        )
    return True


def verify_admin_key(authorization: Optional[str] = Header(None)) -> bool:
    """Verify Admin API key (sensitive routes only)."""
    if authorization != ADMIN_API_KEY:
        raise HTTPException(
            status_code=403,
            detail="Forbidden - Admin access required"
        )
    return True


# =============================================================================
# ENDPOINTS
# =============================================================================

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    config = get_config()
    return HealthResponse(
        status="ok",
        # detection_model=config.detection.model_path if models.is_detection_loaded() else None,
        # classification_model=config.classification.model_path if models.is_classification_loaded() else None,
        detection_loaded=models.is_detection_loaded(),
        classification_loaded=models.is_classification_loaded()
    )


@app.post("/detectAcne", response_model=DetectAcneResponse)
async def detect_acne(
    request: Request,
    authorized: bool = Depends(verify_api_key)
):
    """
    Main detection and classification endpoint.
    
    Accepts multipart/form-data with an image file.
    Returns detected acne regions with classification.
    
    Compatible with .NET API format:
    - Input: Form file upload
    - Output: {refId, average, details}
    """
    config = get_config()
    
    # Parse form data
    form = await request.form()
    image_file = form.get("file") or form.get("image")
    
    if image_file is None:
        # Try to get any file from form
        for key, value in form.items():
            if hasattr(value, 'read'):
                image_file = value
                break
    
    if image_file is None:
        raise HTTPException(
            status_code=400,
            detail="Không tìm thấy file ảnh trong request."
        )
    
    # Generate request ID
    request_id = f"{datetime.now().strftime('%y%m%d%H%M%S')}-{uuid.uuid4()}"
    
    try:
        # Read image
        contents = await image_file.read()
        
        # Check size
        if len(contents) > config.storage.max_image_size_mb * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail=f"File quá lớn. Tối đa {config.storage.max_image_size_mb}MB."
            )
        
        # Open image
        try:
            image = Image.open(io.BytesIO(contents))
            image = image.convert('RGB')
        except Exception:
            raise HTTPException(
                status_code=400,
                detail="Không thể đọc file ảnh. Vui lòng sử dụng định dạng JPG/PNG."
            )
        
        # Save image if configured
        if config.storage.save_images:
            save_path = Path(config.storage.images_dir) / f"{request_id}.jpg"
            image.save(save_path, "JPEG")
        
        # Run detection
        boxes = models.detect_boxes(
            image,
            conf_threshold=config.detection.confidence_threshold,
            iou_threshold=config.detection.iou_threshold
        )
        
        # Process each box
        details = []
        label_scores = defaultdict(lambda: {'sum': 0.0, 'count': 0})
        
        for box in boxes:
            bbox = box['bbox']  # [x1, y1, x2, y2]
            
            # Calculate bbox size
            bbox_width = bbox[2] - bbox[0]
            bbox_height = bbox[3] - bbox[1]
            
            # Skip crops that are too small
            if bbox_width < config.classification.min_crop_size or bbox_height < config.classification.min_crop_size:
                # Skip this detection - crop too small for reliable classification
                continue
            
            # Crop image
            cropped = models.crop_image(image, bbox)
            
            # Classify cropped region
            classifications = models.classify_image(
                cropped,
                min_score=config.classification.min_score,
                exclude_classes=config.classification.exclude_classes
            )
            
            # Build detail entry
            detail = BoxDetail(
                x1=bbox[0],
                y1=bbox[1],
                x2=bbox[2],
                y2=bbox[3],
                data=[
                    ClassificationResult(
                        type=c['type'],
                        label=c['label'],
                        percent=c['percent']
                    )
                    for c in classifications
                ]
            )
            details.append(detail)
            
            # Accumulate for average
            for c in classifications:
                label_scores[c['type']]['sum'] += c['percent']
                label_scores[c['type']]['count'] += 1
        
        # Calculate averages
        average = []
        for type_name, scores in label_scores.items():
            if scores['count'] > 0:
                avg_percent = scores['sum'] / scores['count']
                average.append(AverageResult(
                    type=type_name,
                    label=get_label_description(type_name),
                    percent=avg_percent
                ))
        
        # Sort by percent descending
        average.sort(key=lambda x: x.percent, reverse=True)
        
        return DetectAcneResponse(
            refId=request_id,
            average=average,
            details=details
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"[Error] Processing failed for {request_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail="Lỗi xử lý ảnh, vui lòng thử lại."
        )


@app.get("/config", response_model=ConfigResponse)
async def get_current_config(authorized: bool = Depends(verify_admin_key)):
    """Get current API configuration. (Admin only)"""
    config = get_config()
    return ConfigResponse(
        detection_confidence=config.detection.confidence_threshold,
        classification_min_score=config.classification.min_score,
        iou_threshold=config.detection.iou_threshold,
        exclude_classes=config.classification.exclude_classes
    )


@app.patch("/config", response_model=ConfigResponse)
async def update_config(
    updates: ConfigUpdate,
    authorized: bool = Depends(verify_admin_key)
):
    """
    Update API configuration at runtime. (Admin only)
    Allows adjusting sensitivity without restart.
    """
    config = get_config()
    
    if updates.detection_confidence is not None:
        config.detection.confidence_threshold = updates.detection_confidence
    
    if updates.classification_min_score is not None:
        config.classification.min_score = updates.classification_min_score
    
    if updates.iou_threshold is not None:
        config.detection.iou_threshold = updates.iou_threshold
    
    return ConfigResponse(
        detection_confidence=config.detection.confidence_threshold,
        classification_min_score=config.classification.min_score,
        iou_threshold=config.detection.iou_threshold,
        exclude_classes=config.classification.exclude_classes
    )


# =============================================================================
# ADDITIONAL ENDPOINTS (Extended API)
# =============================================================================

@app.post("/detect-only")
async def detect_only(
    request: Request,
    authorized: bool = Depends(verify_api_key)
):
    """
    Detection only - returns bounding boxes without classification.
    Useful for debugging or when classification is not needed.
    """
    config = get_config()
    
    form = await request.form()
    image_file = None
    for key, value in form.items():
        if hasattr(value, 'read'):
            image_file = value
            break
    
    if image_file is None:
        raise HTTPException(status_code=400, detail="No image file found")
    
    contents = await image_file.read()
    image = Image.open(io.BytesIO(contents)).convert('RGB')
    
    boxes = models.detect_boxes(
        image,
        conf_threshold=config.detection.confidence_threshold,
        iou_threshold=config.detection.iou_threshold
    )
    
    return {
        "count": len(boxes),
        "boxes": boxes
    }


@app.post("/classify-only")
async def classify_only(
    request: Request,
    authorized: bool = Depends(verify_api_key)
):
    """
    Classification only - classifies entire image without detection.
    Useful for pre-cropped images.
    """
    config = get_config()
    
    form = await request.form()
    image_file = None
    for key, value in form.items():
        if hasattr(value, 'read'):
            image_file = value
            break
    
    if image_file is None:
        raise HTTPException(status_code=400, detail="No image file found")
    
    contents = await image_file.read()
    image = Image.open(io.BytesIO(contents)).convert('RGB')
    
    classifications = models.classify_image(
        image,
        min_score=config.classification.min_score,
        exclude_classes=config.classification.exclude_classes
    )
    
    return {
        "classifications": classifications
    }


@app.get("/classes")
async def get_classes():
    """Get available classification classes."""
    classes = models.get_classification_classes()
    return {
        "classes": classes,
        "descriptions": {c: get_label_description(c) for c in classes}
    }


# =============================================================================
# CHAT ENDPOINT
# =============================================================================

@app.post("/chat")
async def chat(
    request: Request,
    authorization: Optional[str] = Header(None)
):
    """
    Chat endpoint for skincare advice.
    Uses Gemini AI for intelligent responses.
    
    Request body:
        {
            "question": str,
            "language": str (optional, default "vi")
        }
    
    Response:
        {
            "response": str,
            "suggested_questions": List[str]
        }
    """
    # Check auth token (different from API key)
    chat_token = os.environ.get("CHAT_TOKEN", "fBFYbcXZ0n975U5GU8Q4uoPbQEcOaTghkcwn2baYrfgCYyLSMU")
    if authorization != f"Bearer {chat_token}":
        raise HTTPException(status_code=401, detail="Unauthorized")
    
    try:
        data = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")
    
    question = data.get('question')
    language = data.get('language', 'vi')
    
    if not question:
        raise HTTPException(status_code=400, detail="Question is required")
    
    from .chat import Chatbot
    chatbot = Chatbot(language)
    result = chatbot.get_response(question)
    
    return result


# =============================================================================
# ERROR HANDLERS
# =============================================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"message": exc.detail}
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    print(f"[Error] Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"message": "Internal server error"}
    )


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    config = get_config()
    uvicorn.run(
        "api.app.main:app",
        host=config.host,
        port=config.port,
        reload=config.debug
    )
