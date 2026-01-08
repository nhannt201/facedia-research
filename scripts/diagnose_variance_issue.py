#!/usr/bin/env python3
"""
Deep Analysis: Why ALL models have same low variance?
=====================================================

PROBLEM: 
- Baseline: variance 0.0105%
- Focal Loss: variance 0.0068% (WORSE!)
- Mixup: variance 0.0053% (WORSE!)
- Light Reg: variance 0.0133% (slightly better but still terrible)

ALL models predict SAME top class for ALL boxes → Problem is NOT regularization!

HYPOTHESIS 1: TFLite Quantization Issue
---------------------------------------
TFLite conversion may be quantizing predictions too aggressively.

Test: Compare Keras model predictions vs TFLite predictions

HYPOTHESIS 2: EfficientNetV2 Feature Collapse
---------------------------------------------
Base model (EfficientNetV2B0) may be extracting nearly identical features 
for small crops (10-40 pixels) of acne images.

Test: Extract embeddings before final layer, measure diversity

HYPOTHESIS 3: Dataset Preprocessing
-----------------------------------
All training images may have been preprocessed in a way that removes 
discriminative features.

Test: Check raw image statistics, histograms, ensure variety

HYPOTHESIS 4: Crop Size Too Small
----------------------------------
Detected boxes are 10-40 pixels → resized to 224x224 → severe upsampling
may destroy discriminative features.

Test: Train on larger crops or use smaller input size (e.g., 96x96)

HYPOTHESIS 5: Classification Task is Actually Hard
--------------------------------------------------
Acne types may genuinely look very similar in small crops, and 
ML.NET worked better due to different feature extraction or 
using context around the crop.

Test: Manual inspection of crops, check if humans can distinguish

Let's test these hypotheses...
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'api' / 'app'))

import numpy as np
from PIL import Image
import json

from models import load_detection_model, detect_boxes, crop_image


def analyze_crop_sizes():
    """Analyze detected crop sizes to understand the scale problem."""
    print("\n" + "="*80)
    print("HYPOTHESIS 4: Crop Size Analysis")
    print("="*80)
    
    load_detection_model('/home/nhan/facedia-research/api/models/detection/model.onnx')
    
    test_images = [
        '/home/nhan/facedia-research/dataset_optimized/images/train/211020112626840963676face.jpg',
        '/home/nhan/facedia-research/dataset_optimized/images/val/21102063004540531986face.jpg',
    ]
    
    all_sizes = []
    
    for img_path in test_images:
        if not Path(img_path).exists():
            continue
            
        img = Image.open(img_path).convert('RGB')
        boxes = detect_boxes(img, conf_threshold=0.05, iou_threshold=0.45)
        
        print(f"\n{Path(img_path).name}: {len(boxes)} boxes")
        
        for i, box in enumerate(boxes[:10]):
            bbox = box['bbox']
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            area = w * h
            
            cropped = crop_image(img, bbox)
            
            print(f"  Box {i+1}: {w:.0f}x{h:.0f}px (area: {area:.0f}px²) → resized to 224x224")
            print(f"          Upscale factor: {224/w:.1f}x width, {224/h:.1f}x height")
            
            all_sizes.append({'width': w, 'height': h, 'area': area})
    
    if len(all_sizes) > 0:
        widths = [s['width'] for s in all_sizes]
        heights = [s['height'] for s in all_sizes]
        areas = [s['area'] for s in all_sizes]
        
        print(f"\n{'='*80}")
        print("STATISTICS:")
        print(f"  Avg crop size: {np.mean(widths):.1f}x{np.mean(heights):.1f}px")
        print(f"  Min crop size: {np.min(widths):.1f}x{np.min(heights):.1f}px")
        print(f"  Max crop size: {np.max(widths):.1f}x{np.max(heights):.1f}px")
        print(f"  Avg area: {np.mean(areas):.0f}px²")
        print(f"  Avg upscale factor: {224/np.mean(widths):.1f}x")
        
        print(f"\n⚠️ CRITICAL FINDING:")
        if np.mean(widths) < 50:
            print(f"  → Crops are VERY SMALL ({np.mean(widths):.0f}px average)")
            print(f"  → Upscaling {224/np.mean(widths):.1f}x may destroy features!")
            print(f"  → This explains why all predictions are similar")
            print(f"\n💡 SOLUTIONS:")
            print(f"  1. Train model with smaller input size (96x96 or 128x128)")
            print(f"  2. Use model designed for small objects (MobileNetV3-Small)")
            print(f"  3. Add context padding around crops (1.5x or 2x bbox)")
            print(f"  4. Use object detection features directly (YOLO embeddings)")


def compare_keras_vs_tflite():
    """Test if TFLite quantization is causing the problem."""
    print("\n" + "="*80)
    print("HYPOTHESIS 1: TFLite Quantization Test")
    print("="*80)
    
    # Check if keras model exists
    keras_model_path = '/home/nhan/facedia-research/training_outputs/classification_mixup/best_model.keras'
    
    if not Path(keras_model_path).exists():
        print(f"❌ Keras model not found: {keras_model_path}")
        return
    
    print(f"✅ Found Keras model: {keras_model_path}")
    print(f"\nTODO: Load Keras model and compare predictions on same crops")
    print(f"      If Keras shows high variance but TFLite doesn't → quantization issue")
    

def check_image_preprocessing():
    """Check if training images have good variety."""
    print("\n" + "="*80)
    print("HYPOTHESIS 3: Dataset Variety Check")
    print("="*80)
    
    dataset_path = Path('/mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW')
    
    if not dataset_path.exists():
        print(f"❌ Dataset not found: {dataset_path}")
        return
    
    # Sample 5 images per class
    class_stats = {}
    
    for class_dir in sorted(dataset_path.iterdir()):
        if not class_dir.is_dir():
            continue
        
        images = list(class_dir.glob('*.jpg'))[:5]
        
        if len(images) == 0:
            continue
        
        means = []
        stds = []
        
        for img_path in images:
            img = Image.open(img_path).convert('RGB')
            img_array = np.array(img)
            
            means.append(np.mean(img_array, axis=(0, 1)))
            stds.append(np.std(img_array, axis=(0, 1)))
        
        class_stats[class_dir.name] = {
            'mean_rgb': np.mean(means, axis=0),
            'std_rgb': np.mean(stds, axis=0),
            'count': len(images)
        }
    
    print(f"\nSampled {len(class_stats)} classes:")
    print(f"{'Class':<30} {'Mean RGB':<30} {'Std RGB':<30}")
    print("-" * 80)
    
    for cls_name, stats in class_stats.items():
        mean_str = f"({stats['mean_rgb'][0]:.1f}, {stats['mean_rgb'][1]:.1f}, {stats['mean_rgb'][2]:.1f})"
        std_str = f"({stats['std_rgb'][0]:.1f}, {stats['std_rgb'][1]:.1f}, {stats['std_rgb'][2]:.1f})"
        print(f"{cls_name:<30} {mean_str:<30} {std_str:<30}")
    
    # Check if all classes have similar statistics
    all_means = [stats['mean_rgb'] for stats in class_stats.values()]
    mean_variance = np.var(all_means, axis=0)
    
    print(f"\n{'='*80}")
    if np.mean(mean_variance) < 100:
        print(f"⚠️ All classes have VERY SIMILAR color distributions!")
        print(f"   Mean variance across classes: {np.mean(mean_variance):.1f}")
        print(f"   This explains low discrimination!")
    else:
        print(f"✅ Classes have reasonable color variety")
        print(f"   Mean variance: {np.mean(mean_variance):.1f}")


def main():
    print("\n" + "="*80)
    print("DEEP ANALYSIS: Why Variance Remains Low?")
    print("="*80)
    
    # Test hypothesis 4 (crop size) first - most likely
    analyze_crop_sizes()
    
    # Test hypothesis 3 (dataset variety)
    check_image_preprocessing()
    
    # Test hypothesis 1 (quantization)
    compare_keras_vs_tflite()
    
    print("\n" + "="*80)
    print("CONCLUSION & NEXT STEPS")
    print("="*80)
    
    print("""
Based on analysis:

1. If crop sizes are < 30px average:
   → SOLUTION: Train with 96x96 or 128x128 input size
   → OR: Add padding (2x bbox) to include context
   
2. If Keras vs TFLite differ significantly:
   → SOLUTION: Use Keras model directly (via TF Serving)
   → OR: Use dynamic range quantization instead of full FP16
   
3. If dataset lacks variety:
   → SOLUTION: Collect more diverse training data
   → OR: Use stronger augmentation (CutMix, AutoAugment)
   
4. ALTERNATIVE: Try ML.NET approach
   → What was different about your ML.NET model?
   → Different architecture? Different preprocessing?
   → Using ResNet50 instead of EfficientNet?
   
5. RADICAL SOLUTION: Multi-scale approach
   → Train 3 models: 96x96, 128x128, 224x224
   → Ensemble predictions based on crop size
   → Small crops (< 30px) → use 96x96 model
   → Large crops (> 100px) → use 224x224 model
""")


if __name__ == '__main__':
    main()
