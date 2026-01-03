# FaceDia API

API nhận diện và phân loại mụn da sử dụng AI. Compatible với API .NET cũ.

## Quick Start

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Docker

```bash
# Prepare models
mkdir -p models/detection models/classification
cp /path/to/detection/model.onnx models/detection/
cp /path/to/classification/model.tflite models/classification/
cp /path/to/classification/model_metadata.json models/classification/

# Build and run
docker-compose up --build -d

# Check logs
docker-compose logs -f
```

## API Endpoints

### Health & Status

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/` | GET | No | Root endpoint |
| `/health` | GET | No | Health check |
| `/wakeUp` | POST | Yes | Warm up models |

### Detection & Classification

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/detectAcne` | POST | Yes | Main endpoint - detect & classify |
| `/detect-only` | POST | Yes | Detection only |
| `/classify-only` | POST | Yes | Classification only |
| `/classes` | GET | No | Get available classes |

### Configuration

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/config` | GET | Yes | Get current config |
| `/config` | PATCH | Yes | Update config |

## Authentication

Tất cả authenticated endpoints yêu cầu header:

```
Authorization: Apikey detectAcneRandomFace2001VNZ
```

## Main Endpoint: `/detectAcne`

### Request

```
POST /detectAcne
Content-Type: multipart/form-data
Authorization: Apikey detectAcneRandomFace2001VNZ

file: <image_file>
```

### Response

```json
{
  "refId": "260103120000-uuid",
  "average": [
    {
      "type": "muntrungca",
      "label": "Mụn trứng cá",
      "percent": 0.85
    },
    {
      "type": "mundauden",
      "label": "Mụn đầu đen",
      "percent": 0.65
    }
  ],
  "details": [
    {
      "x1": 100.5,
      "y1": 150.2,
      "x2": 200.8,
      "y2": 250.3,
      "data": [
        {
          "type": "muntrungca",
          "label": "Mụn trứng cá",
          "percent": 0.92
        }
      ]
    }
  ]
}
```

## Configuration

### config.json

```json
{
  "API_KEY": "Apikey detectAcneRandomFace2001VNZ",
  "HOST": "0.0.0.0",
  "PORT": 8000,
  "DEBUG": false,
  
  "DETECTION": {
    "MODEL_PATH": "/app/models/detection/model.onnx",
    "CONFIDENCE_THRESHOLD": 0.25,
    "IOU_THRESHOLD": 0.45
  },
  
  "CLASSIFICATION": {
    "MODEL_PATH": "/app/models/classification/model.tflite",
    "METADATA_PATH": "/app/models/classification/model_metadata.json",
    "MIN_SCORE": 0.05,
    "EXCLUDE_CLASSES": ["N_LoChanLong"]
  }
}
```

### Runtime Config Update

```bash
curl -X PATCH http://localhost:8000/config \
  -H "Authorization: Apikey detectAcneRandomFace2001VNZ" \
  -H "Content-Type: application/json" \
  -d '{
    "detection_confidence": 0.3,
    "classification_min_score": 0.1
  }'
```

## Postman Collection

Import `postman_collection.json` vào Postman để test API.

## Raspberry Pi 4 Deployment

### Build for ARM64

```bash
docker buildx build --platform linux/arm64 -t facedia-api:arm64 .
```

### Run

```bash
docker run -d \
  --name facedia-api \
  -p 8000:8000 \
  -v $(pwd)/models:/app/models:ro \
  -v $(pwd)/datasets:/app/datasets \
  --memory=2g \
  facedia-api:arm64
```

### Resource Limits (Pi 4 - 4GB RAM)

```yaml
deploy:
  resources:
    limits:
      memory: 2G
    reservations:
      memory: 512M
```
