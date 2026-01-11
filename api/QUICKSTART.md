# FaceDia API - Quick Start Guide

## 🧪 Test Local (Không cần Docker)

Để test nhanh xem chat model có hoạt động không:

```bash
cd /home/nhan/facedia-research/api
./run_chat_test.sh
```

Script này sẽ:
- Tự động tạo virtual environment
- Cài đặt dependencies (torch, transformers, sentencepiece, accelerate)
- Chạy test chat và hiển thị kết quả

**Output mong đợi:**
```
✅ Model loaded successfully!
✅ Inference successful!
💬 Response: [AI response về trị mụn]
```

## 🐳 Deploy Production với Docker

### 1. Kiểm tra cấu hình

```bash
./check_docker_config.sh
```

Đảm bảo tất cả ✅ trước khi build.

### 2. Build Docker image

```bash
docker compose build
```

### 3. Start API

```bash
docker compose up -d
```

### 4. Check logs

```bash
docker compose logs -f facedia-api
```

Nên thấy:
```
Loading model from /app/models/gemma3-1b-acne-merged...
✅ Model loaded successfully
```

### 5. Test API

```bash
# Health check
curl http://localhost:8000/health

# Chat endpoint
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Làm sao để trị mụn?", "language": "vi"}'
```

**Response:**
```json
{
  "response": "Để trị mụn hiệu quả, bạn cần...",
  "suggested_questions": [...]
}
```

## 📁 Cấu trúc Project

```
api/
├── app/                    # Application code
│   ├── main.py            # FastAPI app
│   ├── chat.py            # Chat logic
│   ├── model_loader.py    # Model loading (FIXED)
│   └── ...
├── models/                # AI models
│   ├── detection/         # YOLO detection
│   ├── classification/    # TFLite classification
│   └── gemma3-1b-acne-merged/  # Chat model (symlink)
├── config/                # Configuration files
├── data/                  # Chat cache
├── datasets/              # Image datasets
├── Dockerfile             # Docker build config
├── docker-compose.yml     # Docker deploy config
├── requirements.txt       # Python dependencies
├── run_chat_test.sh       # Local test script
└── check_docker_config.sh # Config validation
```

## 🔧 Key Fixes

### model_loader.py
```python
# ✅ FIXED: Use local_files_only to avoid HuggingFace Hub errors
self.tokenizer = AutoTokenizer.from_pretrained(
    model_path, 
    use_fast=True,
    trust_remote_code=True,
    local_files_only=True  # Load from local path
)

# ✅ FIXED: Use dtype instead of torch_dtype (deprecated)
self.model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.float32,  # Use FP32 for CPU
    low_cpu_mem_usage=True,
    trust_remote_code=True,
    local_files_only=True
).to(self.device)
```

### requirements.txt
```
torch==2.9.1
transformers==4.57.3
sentencepiece==0.2.0
protobuf==5.27.2
accelerate>=0.20.0  # Added for model loading
```

### docker-compose.yml
```yaml
volumes:
  # Chat model mounted from host
  - /home/nhan/llm-custom/gemma3-1b-acne-merged:/app/models/gemma3-1b-acne-merged:ro
```

## 🚨 Troubleshooting

### ❌ "HFValidationError: Repo id must be in the form..."
**Fixed!** Added `local_files_only=True` in model_loader.py

### ❌ "torch_dtype is deprecated"
**Fixed!** Changed to `dtype=torch.float32`

### ❌ "requires accelerate"
**Fixed!** Added accelerate to requirements.txt

### ⚠️ Tokenizer regex warning
This is a known issue with the model, doesn't affect functionality. Can be ignored.

## 📊 Performance

- **Model**: Gemma 3 1B (1 billion parameters)
- **Size**: ~2GB
- **Loading time**: 30-60 seconds
- **Inference**: 2-5 seconds per response (CPU)
- **Memory**: ~3-4GB RAM

## 🎯 Next Steps

1. ✅ Local test passed
2. Build Docker image
3. Test in Docker container
4. Deploy to production
5. Monitor logs and performance
