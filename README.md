# FaceDia Research - Acne Detection & Classification

Hệ thống AI nhận diện và phân loại mụn da, tối ưu cho Raspberry Pi 4.

## Cấu trúc Project

```
facedia-research/
├── api/                      # Python FastAPI Server
│   ├── app/                  # Application code
│   │   ├── main.py          # API endpoints
│   │   ├── models.py        # ML inference
│   │   ├── config.py        # Configuration
│   │   ├── schemas.py       # Pydantic schemas
│   │   └── chat.py          # Chatbot module (Gemini AI)
│   ├── config/              # Configuration files
│   ├── models/              # Trained models
│   │   ├── detection/       # YOLO detection model (ONNX)
│   │   └── classification/  # Skin classifier (TFLite)
│   ├── tests/               # API tests
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── requirements.txt
│   └── postman_collection.json
│
├── classification/           # Classification Training
│   ├── scripts/             # Training & test scripts
│   │   ├── train_classifier.py
│   │   └── test_classifier.py
│   └── models/              # Trained classification models
│
├── dataset/                  # YOLO Detection Dataset
│   ├── images/              # Train/Val images
│   └── labels/              # YOLO format annotations
│
├── scripts/                  # Utility scripts
│   ├── train_yolov8.sh      # Train YOLO detection
│   └── ...
│
└── yolov8m.pt               # Pre-trained YOLO weights
```

## Quick Start

### 1. Chạy API locally

```bash
cd api
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 2. Docker

```bash
cd api
docker-compose up --build -d
```

### 3. Test API

Import `api/postman_collection.json` vào Postman hoặc chạy test script:
```bash
python api/tests/test_api.py --folder /path/to/test/images --limit 10
```

## API Endpoints

### Core Endpoints (Compatible với .NET API cũ)

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/health` | GET | None | Health check |
| `/wakeUp` | POST | API Key | Warm up models |
| `/detectAcne` | POST | API Key | Main endpoint - detect & classify |
| `/config` | GET/PATCH | API Key | View/Update config |

### Extended Endpoints

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/detect-only` | POST | API Key | Detection only |
| `/classify-only` | POST | API Key | Classification only |
| `/classes` | GET | None | List classes |
| `/chat` | POST | Bearer Token | AI chatbot |

### Authentication

```
# Detection API
Authorization: Apikey detectAcneRandomFace2001VNZ

# Chat API  
Authorization: Bearer fBFYbcXZ0n975U5GU8Q4uoPbQEcOaTghkcwn2baYrfgCYyLSMU
```

## Response Format

### /detectAcne Response
```json
{
  "refId": "260103075618-xxxx",
  "average": [{"type": "muntrungca", "label": "Mụn trứng cá", "percent": 0.137}],
  "details": [{"x1": 276, "y1": 391, "x2": 286, "y2": 400, "data": [...]}]
}
```

### /chat Response
```json
{
  "response": "Mụn trứng cá là tình trạng phổ biến...",
  "suggested_questions": ["Làm sao trị mụn?", "..."]
}
```

## Training

### Classification Model

```bash
cd classification/scripts
python train_classifier.py \
    --dataset "/mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW" \
    --epochs 30 \
    --output-name "skin_classifier_v2"
```

### Detection Model (YOLO)

```bash
./scripts/train_yolov8.sh
```

## Models

- **Detection**: YOLOv8m → ONNX (~100MB)
- **Classification**: MobileNetV2 → TFLite (~10MB, FP16: ~5MB)

## Deploy to Pi 4

API được tối ưu để chạy trên CPU (không cần GPU):

1. Build Docker image cho ARM64:
```bash
docker buildx build --platform linux/arm64 -t facedia-api:arm64 api/
```

2. Transfer image lên Pi 4

3. Run:
```bash
docker run -d -p 8000:8000 \
    -v $(pwd)/models:/app/models:ro \
    --memory=2g \
    facedia-api:arm64
```

Hoặc chạy trực tiếp:
```bash
pip install tflite-runtime onnxruntime
cd api && uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Dataset Classes

| Type | Label |
|------|-------|
| MunCam_MunBaNhon | Mụn cám/Mụn bã nhờn |
| MunDauDen | Mụn đầu đen |
| MunDauTrang | Mụn đầu trắng |
| MunDinhRau_DauDinh | Mụn đỉnh râu/Đầu đỉnh |
| MunMu | Mụn mủ |
| MunNotNang_MunBoc | Mụn nốt nang/Mụn bọc |
| MunThit | Mụn thịt |
| MunTrungCa | Mụn trứng cá |
| N_LoChanLong | Lỗ chân lông (excluded) |

## Environment Variables

```bash
# API Config
API_KEY=Apikey detectAcneRandomFace2001VNZ
CHAT_TOKEN=fBFYbcXZ0n975U5GU8Q4uoPbQEcOaTghkcwn2baYrfgCYyLSMU

# Model paths (optional - defaults to api/models/)
DETECTION_MODEL_PATH=/app/models/detection/model.onnx
CLASSIFICATION_MODEL_PATH=/app/models/classification/model.tflite

# Gemini API for Chat (optional)
GEMINI_API_KEY=your_gemini_api_key

# Performance tuning
DETECTION_CONFIDENCE=0.01  # Lower = more detections
CLASSIFICATION_MIN_SCORE=0.05
```

