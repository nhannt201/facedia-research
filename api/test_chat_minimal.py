#!/usr/bin/env python3
"""
Automated Chat Test - Tests chat functionality
"""

import os
import sys

MODEL_PATH = "/home/nhan/llm-custom/gemma3-1b-acne-merged"

print("="*70)
print("🔍 FaceDia Chat - Automated Test")
print("="*70)

# Step 1: Check model directory
print("\n[1/5] Checking model directory...")
if os.path.exists(MODEL_PATH):
    print(f"✅ Model directory found: {MODEL_PATH}")
    files = os.listdir(MODEL_PATH)
    print(f"    Contains {len(files)} files")
    
    # Check for required files
    required = ['config.json', 'tokenizer.json', 'model.safetensors']
    for req in required:
        if req in files:
            print(f"    ✓ {req}")
        else:
            print(f"    ✗ {req} (missing)")
else:
    print(f"❌ Model directory not found: {MODEL_PATH}")
    sys.exit(1)

# Step 2: Import torch
print("\n[2/5] Importing PyTorch...")
try:
    import torch
    print(f"✅ PyTorch {torch.__version__} imported")
    print(f"    Device: {torch.device('cpu')}")
except ImportError as e:
    print(f"❌ PyTorch not installed: {e}")
    print("    Run: pip install torch==2.9.1")
    sys.exit(1)

# Step 3: Import transformers
print("\n[3/5] Importing Transformers...")
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import transformers
    print(f"✅ Transformers {transformers.__version__} imported")
except ImportError as e:
    print(f"❌ Transformers not installed: {e}")
    print("    Run: pip install transformers==4.57.3")
    sys.exit(1)

# Step 4: Load tokenizer
print("\n[4/5] Loading tokenizer...")
try:
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        use_fast=True,
        trust_remote_code=True,
        local_files_only=True
    )
    print(f"✅ Tokenizer loaded")
    print(f"    Vocab size: {tokenizer.vocab_size:,}")
    print(f"    Model max length: {tokenizer.model_max_length:,}")
except Exception as e:
    print(f"❌ Failed to load tokenizer: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 5: Load model
print("\n[5/5] Loading model (this may take 30-60 seconds)...")
try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=True
    ).to('cpu')
    print(f"✅ Model loaded successfully!")
    
    # Get model info
    total_params = sum(p.numel() for p in model.parameters())
    print(f"    Total parameters: {total_params:,}")
    print(f"    Model type: {model.__class__.__name__}")
    
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 6: Test inference
print("\n[6/6] Testing inference...")
try:
    test_input = "User: Làm sao để trị mụn?\nAssistant:"
    print(f"    Input: {test_input}")
    
    inputs = tokenizer(test_input, return_tensors="pt", truncation=True, max_length=512)
    print(f"    Tokenized: {inputs.input_ids.shape}")
    
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_new_tokens=50,  # Short test
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Remove prompt
    if test_input in response:
        response = response.replace(test_input, "").strip()
    
    print(f"✅ Inference successful!")
    print(f"\n💬 Response:")
    print(f"    {response[:200]}...")
    
except Exception as e:
    print(f"❌ Inference failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*70)
print("✅ All tests passed! Chat system is working.")
print("="*70)
print("\nNext steps:")
print("  1. Run full test: python3 test_chat_standalone.py")
print("  2. Start Docker: docker compose up -d")
print("  3. Test API: curl -X POST http://localhost:8000/chat \\")
print("              -H 'Content-Type: application/json' \\")
print("              -d '{\"question\": \"Làm sao để trị mụn?\", \"language\": \"vi\"}'")
