#!/usr/bin/env python3
"""
Test variance của model 96x96 trên ảnh thật
"""
import sys
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from app.models import detect_boxes, classify_image, crop_image
from PIL import Image


def test_variance():
    """Test xem model 96x96 có cải thiện variance không"""
    
    # Test images
    test_images = [
        "/mnt/e/FaceDiaLabs/datasets/facedia/All_Clean_Datasets/2110201038461957192077face.jpg",
        "/mnt/e/FaceDiaLabs/datasets/facedia/All_Clean_Datasets/211020104106297018642face.jpg",
    ]
    
    print("\n" + "="*80)
    print("TESTING MODEL 96x96 VARIANCE")
    print("="*80)
    
    for img_path in test_images:
        if not Path(img_path).exists():
            print(f"\n⚠️  Skip: {img_path} (not found)")
            continue
        
        print(f"\n📸 Testing: {img_path}")
        
        # Load image
        image = Image.open(img_path)
        
        # Detect boxes
        boxes = detect_boxes(image)
        print(f"   Detected {len(boxes)} boxes")
        
        if len(boxes) == 0:
            continue
        
        # Classify all boxes
        results = []
        for i, bbox in enumerate(boxes):
            crop = crop_image(image, bbox)
            result = classify_image(crop)
            results.append(result)
            
            top_class = result['predictions'][0]
            print(f"   Box {i+1}: {top_class['class_name']} ({top_class['confidence']*100:.2f}%)")
        
        # Calculate variance
        all_confidences = []
        for result in results:
            confidences = [p['confidence'] for p in result['predictions']]
            all_confidences.append(confidences)
        
        # Variance across boxes for each class
        all_confidences = np.array(all_confidences)  # Shape: (num_boxes, num_classes)
        
        # Standard deviation for top class across all boxes
        top_confidences = all_confidences[:, 0]  # Get top class confidence for each box
        variance_pct = np.std(top_confidences) * 100
        
        # Entropy (diversity measure)
        mean_probs = np.mean(all_confidences, axis=0)
        entropy = -np.sum(mean_probs * np.log2(mean_probs + 1e-10))
        
        # Diversity: how many unique top-1 classes
        top_classes = [r['predictions'][0]['class_name'] for r in results]
        unique_classes = len(set(top_classes))
        diversity_ratio = unique_classes / len(boxes)
        
        print(f"\n   📊 METRICS:")
        print(f"      Variance (std): {variance_pct:.4f}%")
        print(f"      Entropy: {entropy:.3f} bits")
        print(f"      Diversity: {unique_classes}/{len(boxes)} ({diversity_ratio*100:.1f}%)")
        
        # Status
        if variance_pct > 0.5:
            status = "✅ GOOD"
        elif variance_pct > 0.1:
            status = "⚠️  MEDIUM"
        else:
            status = "❌ LOW"
        
        print(f"      Status: {status}")
    
    print("\n" + "="*80)
    print("Comparison with baseline (224x224):")
    print("  Baseline variance: 0.01-0.02% (all boxes predict same class)")
    print("  Target variance: >0.5% (boxes should differ)")
    print("="*80 + "\n")


if __name__ == '__main__':
    test_variance()
