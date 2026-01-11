#!/bin/bash
# Test Docker setup without actually running
# This checks if Docker files are valid

echo "🐳 FaceDia Docker Configuration Check"
echo "======================================================================"

echo ""
echo "📋 Checking files..."
[ -f "Dockerfile" ] && echo "✅ Dockerfile exists" || echo "❌ Dockerfile missing"
[ -f "docker-compose.yml" ] && echo "✅ docker-compose.yml exists" || echo "❌ docker-compose.yml missing"
[ -f "requirements.txt" ] && echo "✅ requirements.txt exists" || echo "❌ requirements.txt missing"
[ -f ".env.example" ] && echo "✅ .env.example exists" || echo "❌ .env.example missing"

echo ""
echo "📂 Checking directories..."
[ -d "app" ] && echo "✅ app/ exists" || echo "❌ app/ missing"
[ -d "config" ] && echo "✅ config/ exists" || echo "❌ config/ missing"
[ -d "models/detection" ] && echo "✅ models/detection/ exists" || echo "❌ models/detection/ missing"
[ -d "models/classification" ] && echo "✅ models/classification/ exists" || echo "❌ models/classification/ missing"
[ -L "models/gemma3-1b-acne-merged" ] && echo "✅ models/gemma3-1b-acne-merged (symlink)" || echo "⚠️  models/gemma3-1b-acne-merged (not symlink)"
[ -d "/home/nhan/llm-custom/gemma3-1b-acne-merged" ] && echo "✅ Chat model target exists" || echo "❌ Chat model target missing"

echo ""
echo "📦 Checking Python dependencies in requirements.txt..."
grep -q "torch" requirements.txt && echo "✅ torch"
grep -q "transformers" requirements.txt && echo "✅ transformers"
grep -q "sentencepiece" requirements.txt && echo "✅ sentencepiece"
grep -q "accelerate" requirements.txt && echo "✅ accelerate"
grep -q "fastapi" requirements.txt && echo "✅ fastapi"
grep -q "onnxruntime" requirements.txt && echo "✅ onnxruntime"
grep -q "tflite-runtime" requirements.txt && echo "✅ tflite-runtime"

echo ""
echo "🔍 Checking critical app files..."
[ -f "app/main.py" ] && echo "✅ app/main.py" || echo "❌ app/main.py missing"
[ -f "app/chat.py" ] && echo "✅ app/chat.py" || echo "❌ app/chat.py missing"
[ -f "app/model_loader.py" ] && echo "✅ app/model_loader.py" || echo "❌ app/model_loader.py missing"

echo ""
echo "🔧 Checking model_loader.py configuration..."
if grep -q "local_files_only=True" app/model_loader.py; then
    echo "✅ local_files_only=True (correct)"
else
    echo "❌ local_files_only not set"
fi

if grep -q "dtype=torch.float32" app/model_loader.py; then
    echo "✅ dtype=torch.float32 (correct, not torch_dtype)"
else
    echo "⚠️  Check dtype parameter"
fi

if grep -q "trust_remote_code=True" app/model_loader.py; then
    echo "✅ trust_remote_code=True"
else
    echo "❌ trust_remote_code not set"
fi

echo ""
echo "======================================================================"
echo "Summary:"
echo "  - Use './run_chat_test.sh' to test locally without Docker"
echo "  - Use 'docker compose build' to build Docker image"
echo "  - Use 'docker compose up -d' to start API in Docker"
echo "======================================================================"
