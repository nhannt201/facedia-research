#!/usr/bin/env python3
"""
Test trained models - Detection and Classification
Validates model output after training
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

# Add project to path
PROJECT_DIR = Path('/home/nhan/facedia-research')
sys.path.insert(0, str(PROJECT_DIR))


def test_detection_model(model_path: Path, test_images_dir: Path = None, num_samples: int = 5):
    """Test ONNX detection model"""
    import numpy as np
    
    print("\n" + "=" * 60)
    print("DETECTION MODEL TEST")
    print("=" * 60)
    
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        return False
    
    print(f"Model: {model_path}")
    print(f"Size: {model_path.stat().st_size / 1024 / 1024:.2f} MB")
    
    try:
        import onnxruntime as ort
        
        # Load model
        print("\nLoading ONNX model...")
        session = ort.InferenceSession(str(model_path), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        
        # Get model info
        input_info = session.get_inputs()[0]
        output_info = session.get_outputs()
        
        print(f"Input: {input_info.name}, shape: {input_info.shape}, dtype: {input_info.type}")
        print(f"Outputs: {[o.name for o in output_info]}")
        
        # Test inference with dummy data
        print("\nTesting inference with dummy data...")
        input_shape = input_info.shape
        if isinstance(input_shape[2], str):
            input_shape = [1, 3, 640, 640]
        
        dummy_input = np.random.randn(*input_shape).astype(np.float32)
        outputs = session.run(None, {input_info.name: dummy_input})
        
        print(f"Output shape: {outputs[0].shape}")
        print("✅ Inference test passed!")
        
        # Test with real images if provided
        if test_images_dir and test_images_dir.exists():
            from PIL import Image
            
            images = list(test_images_dir.glob('*.jpg'))[:num_samples]
            if images:
                print(f"\nTesting with {len(images)} real images...")
                
                for img_path in images:
                    img = Image.open(img_path).convert('RGB')
                    img_resized = img.resize((640, 640))
                    img_array = np.array(img_resized).transpose(2, 0, 1).astype(np.float32) / 255.0
                    img_array = np.expand_dims(img_array, 0)
                    
                    outputs = session.run(None, {input_info.name: img_array})
                    
                    # Parse YOLO output (simplified)
                    detections = outputs[0]
                    print(f"  {img_path.name}: output shape {detections.shape}")
                
                print("✅ Real image tests passed!")
        
        return True
        
    except ImportError:
        print("⚠️ onnxruntime not installed. Install with: pip install onnxruntime-gpu")
        return False
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False


def test_classification_model(model_path: Path, test_images_dir: Path = None, num_samples: int = 5):
    """Test TFLite classification model"""
    import numpy as np
    
    print("\n" + "=" * 60)
    print("CLASSIFICATION MODEL TEST")
    print("=" * 60)
    
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        return False
    
    print(f"Model: {model_path}")
    print(f"Size: {model_path.stat().st_size / 1024 / 1024:.2f} MB")
    
    # Load metadata
    metadata_path = model_path.parent / 'model_metadata.json'
    class_names = []
    if metadata_path.exists():
        with open(metadata_path) as f:
            metadata = json.load(f)
            class_names = metadata.get('class_names', [])
            print(f"Classes: {class_names}")
    
    # Also check class_names.txt
    class_names_path = model_path.parent / 'class_names.txt'
    if class_names_path.exists() and not class_names:
        with open(class_names_path) as f:
            class_names = [line.strip() for line in f if line.strip()]
            print(f"Classes: {class_names}")
    
    try:
        import tensorflow as tf
        
        # Load TFLite model
        print("\nLoading TFLite model...")
        interpreter = tf.lite.Interpreter(model_path=str(model_path))
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        print(f"Input: shape={input_details[0]['shape']}, dtype={input_details[0]['dtype']}")
        print(f"Output: shape={output_details[0]['shape']}, dtype={output_details[0]['dtype']}")
        
        # Test inference with dummy data
        print("\nTesting inference with dummy data...")
        input_shape = input_details[0]['shape']
        dummy_input = np.random.randn(*input_shape).astype(np.float32)
        
        interpreter.set_tensor(input_details[0]['index'], dummy_input)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])
        
        print(f"Output shape: {output.shape}")
        print(f"Output sum: {output.sum():.4f} (should be ~1.0 for softmax)")
        print("✅ Inference test passed!")
        
        # Test with real images if provided
        if test_images_dir and test_images_dir.exists():
            from PIL import Image
            
            # Find images in subdirectories (class folders)
            images = []
            for cls_dir in test_images_dir.iterdir():
                if cls_dir.is_dir():
                    images.extend(list(cls_dir.glob('*.jpg'))[:2])
            
            if not images:
                images = list(test_images_dir.glob('*.jpg'))[:num_samples]
            
            if images:
                print(f"\nTesting with {len(images)} real images...")
                
                img_size = (input_shape[1], input_shape[2])
                
                for img_path in images[:num_samples]:
                    img = Image.open(img_path).convert('RGB')
                    img_resized = img.resize(img_size)
                    img_array = np.array(img_resized).astype(np.float32)
                    
                    # Preprocess (EfficientNet style)
                    img_array = tf.keras.applications.efficientnet_v2.preprocess_input(img_array)
                    img_array = np.expand_dims(img_array, 0)
                    
                    interpreter.set_tensor(input_details[0]['index'], img_array)
                    interpreter.invoke()
                    output = interpreter.get_tensor(output_details[0]['index'])
                    
                    pred_class = np.argmax(output[0])
                    confidence = output[0][pred_class]
                    
                    class_name = class_names[pred_class] if pred_class < len(class_names) else f"class_{pred_class}"
                    print(f"  {img_path.name}: {class_name} ({confidence*100:.1f}%)")
                
                print("✅ Real image tests passed!")
        
        return True
        
    except ImportError:
        print("⚠️ TensorFlow not installed")
        return False
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description='Test FaceDia models')
    parser.add_argument('--detection', action='store_true', help='Test detection model')
    parser.add_argument('--classification', action='store_true', help='Test classification model')
    parser.add_argument('--all', action='store_true', help='Test all models')
    
    args = parser.parse_args()
    
    if args.all or (not args.detection and not args.classification):
        args.detection = True
        args.classification = True
    
    print("=" * 60)
    print("FACEDIA MODEL TESTING")
    print(f"Time: {datetime.now()}")
    print("=" * 60)
    
    results = {}
    
    if args.detection:
        det_model = PROJECT_DIR / 'api' / 'models' / 'detection' / 'model.onnx'
        test_images = PROJECT_DIR / 'dataset_optimized' / 'images' / 'val'
        results['detection'] = test_detection_model(det_model, test_images)
    
    if args.classification:
        cls_model = PROJECT_DIR / 'api' / 'models' / 'classification' / 'model.tflite'
        test_images = Path('/mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW')
        results['classification'] = test_classification_model(cls_model, test_images)
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    for name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"  {name}: {status}")
    
    all_passed = all(results.values())
    print("\n" + ("✅ All tests passed!" if all_passed else "❌ Some tests failed!"))
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
