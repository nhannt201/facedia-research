#!/usr/bin/env python3
"""
Convert Gemma 3 1B model to GGUF Q4_K_M format for optimal Pi 4 performance
"""

import os
import sys
import subprocess
from pathlib import Path

MODEL_PATH = "/home/nhan/llm-custom/gemma3-1b-acne-merged"
OUTPUT_DIR = "/home/nhan/llm-custom"
OUTPUT_NAME = "gemma3-1b-acne-merged-Q4_K_M.gguf"
LLAMA_CPP_PATH = "/tmp/llama.cpp"

print("="*70)
print("🔄 Converting Gemma 3 1B to GGUF Q4_K_M Format")
print("="*70)

# Step 1: Check source model
print(f"\n[1/4] Checking source model...")
if not os.path.exists(MODEL_PATH):
    print(f"❌ Model not found: {MODEL_PATH}")
    sys.exit(1)

model_files = os.listdir(MODEL_PATH)
if "model.safetensors" not in model_files:
    print(f"❌ model.safetensors not found in {MODEL_PATH}")
    sys.exit(1)

print(f"✅ Source model found: {MODEL_PATH}")
print(f"   Files: {', '.join(model_files[:5])}...")

# Step 2: Convert to FP16 GGUF first
print(f"\n[2/4] Converting to FP16 GGUF (intermediate)...")
fp16_output = os.path.join(OUTPUT_DIR, "gemma3-1b-acne-merged-FP16.gguf")

convert_script = os.path.join(LLAMA_CPP_PATH, "convert_hf_to_gguf.py")
if not os.path.exists(convert_script):
    print(f"❌ Conversion script not found: {convert_script}")
    print(f"   Please build llama.cpp first: cd {LLAMA_CPP_PATH} && make")
    sys.exit(1)

try:
    cmd = [
        sys.executable,
        convert_script,
        MODEL_PATH,
        "--outfile", fp16_output,
        "--outtype", "f16"
    ]
    print(f"   Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"✅ FP16 GGUF created: {fp16_output}")
except Exception as e:
    print(f"❌ Conversion failed: {e}")
    sys.exit(1)

# Step 3: Quantize to Q4_K_M
print(f"\n[3/4] Quantizing to Q4_K_M (3x smaller, 3x faster)...")
quantize_bin = os.path.join(LLAMA_CPP_PATH, "llama-quantize")
final_output = os.path.join(OUTPUT_DIR, OUTPUT_NAME)

if not os.path.exists(quantize_bin):
    print(f"❌ llama-quantize not found: {quantize_bin}")
    print(f"   Please build llama.cpp first: cd {LLAMA_CPP_PATH} && make")
    sys.exit(1)

try:
    cmd = [
        quantize_bin,
        fp16_output,
        final_output,
        "Q4_K_M"
    ]
    print(f"   Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"✅ Q4_K_M GGUF created: {final_output}")
except Exception as e:
    print(f"❌ Quantization failed: {e}")
    sys.exit(1)

# Step 4: Cleanup and verify
print(f"\n[4/4] Cleanup and verification...")
if os.path.exists(fp16_output):
    os.remove(fp16_output)
    print(f"   Removed intermediate file: {fp16_output}")

if os.path.exists(final_output):
    size_mb = os.path.getsize(final_output) / (1024 * 1024)
    print(f"✅ Final model: {final_output}")
    print(f"   Size: {size_mb:.1f} MB (~3x smaller than original)")
else:
    print(f"❌ Final model not found!")
    sys.exit(1)

print("\n" + "="*70)
print("✅ Conversion Complete!")
print("="*70)
print(f"\nNext steps:")
print(f"  1. Create symlink in api/models/:")
print(f"     cd /home/nhan/facedia-research/api/models")
print(f"     ln -sf {final_output} gemma3-1b-acne-Q4_K_M.gguf")
print(f"  2. Update MODEL_PATH in .env to use GGUF model")
print(f"  3. Restart API")
