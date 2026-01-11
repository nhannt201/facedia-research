#!/bin/bash
set -e

echo "🧪 FaceDia Chat - Auto Test"
echo "======================================================================"

# Create venv if not exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate and install
echo "🔌 Activating venv..."
source venv/bin/activate

echo "📥 Installing dependencies..."
pip install -q --upgrade pip
pip install -q torch==2.9.1 transformers==4.57.3 sentencepiece==0.2.0 protobuf==5.27.2 accelerate

echo ""
echo "======================================================================"
echo "🧪 Running Chat Test..."
echo "======================================================================"
python3 test_chat_minimal.py

deactivate
