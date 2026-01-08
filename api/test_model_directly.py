#!/usr/bin/env python3
"""
Test model 96x96 trực tiếp với crop images
"""
import sys
import numpy as np
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from app.models import classify_image, load_classification_model
from PIL import Image


def test_model_on_crops():
    """Test model trên nhiều crop images để xem variance"""
    
    # Load classification model
    model_path = Path(__file__).parent / "models" / "classification" / "model.tflite"
    metadata_path = Path(__file__).parent / "models" / "classification" / "model_metadata.json"
    
    print(f"\n📦 Loading model: {model_path}")
    if not load_classification_model(str(model_path), str(metadata_path)):
        print("❌ Failed to load model!")
        return
    print("✅ Model loaded successfully\n")
    
    # Get random crops from different classes
    dataset_path = Path("/mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW")
    
    print("\n" + "="*80)
    print("TESTING MODEL 96x96 - Direct Classification")
    print("="*80)
    
    # Test: nhiều ảnh từ cùng 1 class
    print("\n🔍 TEST 1: Multiple images from SAME class (MunCam_MunBaNhon)")
    print("   Expected: Should ALL predict same class with HIGH confidence")
    print("   Variance: Should be LOW (<0.5%)")
    
    class_dir = dataset_path / "MunCam_MunBaNhon"
    images = list(class_dir.glob("*.jpg"))[:8]
    
    results = []
    for i, img_path in enumerate(images):
        image = Image.open(img_path)
        result = classify_image(image)  # Returns list of {type, label, percent}
        results.append(result)
        
        if len(result) > 0:
            top = result[0]
            print(f"   {img_path.name}: {top['label']} ({top['percent']*100:.2f}%)")
        else:
            print(f"   {img_path.name}: NO PREDICTION")
    
    # Calculate metrics
    all_confidences = np.array([[p['percent'] for p in r] for r in results])
    top_confidences = all_confidences[:, 0]
    variance_pct = np.std(top_confidences) * 100
    
    top_classes = [r[0]['label'] if len(r) > 0 else 'none' for r in results]
    unique_classes = len(set(top_classes))
    diversity = unique_classes / len(results)
    
    print(f"\n   📊 Metrics:")
    print(f"      Variance: {variance_pct:.4f}%")
    print(f"      Diversity: {unique_classes}/{len(results)} ({diversity*100:.0f}%)")
    print(f"      Status: {'✅ PASS' if variance_pct < 5.0 and diversity < 0.3 else '❌ FAIL'}")
    
    # Test: ảnh từ KHÁC class
    print("\n" + "-"*80)
    print("🔍 TEST 2: Images from DIFFERENT classes")
    print("   Expected: Should predict DIFFERENT classes")
    print("   Diversity: Should be HIGH (>60%)")
    
    class_dirs = list(dataset_path.iterdir())[:8]
    results2 = []
    
    for class_dir in class_dirs:
        if not class_dir.is_dir():
            continue
        images = list(class_dir.glob("*.jpg"))
        if len(images) == 0:
            continue
        
        img_path = images[0]
        image = Image.open(img_path)
        result = classify_image(image)
        results2.append(result)
        
        if len(result) > 0:
            top = result[0]
            print(f"   {class_dir.name}: {top['label']} ({top['percent']*100:.2f}%)")
        else:
            print(f"   {class_dir.name}: NO PREDICTION")
    
    # Calculate metrics
    all_confidences2 = np.array([[p['percent'] for p in r] for r in results2])
    
    top_classes2 = [r[0]['label'] if len(r) > 0 else 'none' for r in results2]
    unique_classes2 = len(set(top_classes2))
    diversity2 = unique_classes2 / len(results2)
    
    # Variance across all predictions
    variance_pct2 = np.std(all_confidences2) * 100
    
    print(f"\n   📊 Metrics:")
    print(f"      Diversity: {unique_classes2}/{len(results2)} ({diversity2*100:.0f}%)")
    print(f"      Variance: {variance_pct2:.4f}%")
    print(f"      Status: {'✅ PASS' if diversity2 > 0.6 else '❌ FAIL'}")
    
    # Final summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("Test 1 (Same class):")
    print(f"  ✅ Low variance ({variance_pct:.4f}% < 5%): {'PASS' if variance_pct < 5.0 else 'FAIL'}")
    print(f"  ✅ Low diversity ({diversity*100:.0f}% < 30%): {'PASS' if diversity < 0.3 else 'FAIL'}")
    
    print("\nTest 2 (Different classes):")
    print(f"  ✅ High diversity ({diversity2*100:.0f}% > 60%): {'PASS' if diversity2 > 0.6 else 'FAIL'}")
    print(f"  ✅ Good variance ({variance_pct2:.4f}%): INFO")
    
    print("\n" + "="*80)
    print("Comparison with baseline (224x224 EfficientNetV2B0):")
    print("  Baseline: ALL images predict same class (diversity ~0%)")
    print("  Model 96x96: Should have >60% diversity for different classes")
    print("="*80 + "\n")


if __name__ == '__main__':
    test_model_on_crops()
