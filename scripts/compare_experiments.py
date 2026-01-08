#!/usr/bin/env python3
"""
Compare All Classification Experiments
======================================

Compares models from:
- Baseline (current model)
- Experiment 1: Focal Loss
- Experiment 3: Mixup
- Experiment 4: Light Regularization

Metrics:
- Validation accuracy
- Prediction variance (primary goal)
- Top-1 diversity
- Prediction entropy
- Per-class performance
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'api' / 'app'))

import json
import numpy as np
from PIL import Image
from collections import defaultdict
import pandas as pd

from models import detect_boxes, load_classification_model, load_detection_model, crop_image, classify_image


def test_model_variance(model_path: Path, test_image: str, name: str):
    """Test model on real image and measure variance."""
    
    print(f"\n{'='*80}")
    print(f"Testing: {name}")
    print(f"Model: {model_path}")
    print(f"{'='*80}")
    
    # Load models
    load_classification_model(str(model_path / 'model.tflite'), None)
    
    # Load test image
    img = Image.open(test_image).convert('RGB')
    
    # Detect boxes
    boxes = detect_boxes(img, conf_threshold=0.05, iou_threshold=0.45)
    print(f"Detected {len(boxes)} boxes")
    
    if len(boxes) == 0:
        return None
    
    # Classify each box
    all_preds = []
    for i, box in enumerate(boxes[:8]):
        cropped = crop_image(img, box['bbox'])
        preds = classify_image(cropped, min_score=0.01, exclude_classes=[])
        
        if len(preds) > 0:
            all_preds.append(preds)
    
    if len(all_preds) == 0:
        return None
    
    # Calculate metrics
    label_scores = defaultdict(list)
    for preds in all_preds:
        for pred in preds:
            label_scores[pred['label']].append(pred['percent'] * 100)
    
    # Variance statistics
    variances = []
    for label, scores in label_scores.items():
        if len(scores) > 1:
            variances.append(np.std(scores))
    
    avg_variance = np.mean(variances) if len(variances) > 0 else 0
    
    # Entropy
    entropies = []
    for preds in all_preds:
        probs = [p['percent'] for p in preds]
        entropy = -np.sum([p * np.log2(p + 1e-10) for p in probs if p > 0])
        entropies.append(entropy)
    
    avg_entropy = np.mean(entropies) if len(entropies) > 0 else 0
    
    # Top-1 diversity
    top1_classes = [preds[0]['label'] for preds in all_preds if len(preds) > 0]
    top1_unique = len(set(top1_classes))
    
    # Load metadata for val accuracy
    val_accuracy = None
    val_loss = None
    metadata_path = model_path / 'model_metadata.json'
    if metadata_path.exists():
        with open(metadata_path) as f:
            metadata = json.load(f)
            val_accuracy = metadata.get('val_accuracy')
            val_loss = metadata.get('val_loss')
    
    results = {
        'name': name,
        'model_path': str(model_path),
        'val_accuracy': val_accuracy,
        'val_loss': val_loss,
        'avg_variance': avg_variance,
        'avg_entropy': avg_entropy,
        'top1_diversity': top1_unique,
        'num_boxes': len(all_preds)
    }
    
    print(f"\nResults:")
    print(f"  Val Accuracy:   {val_accuracy*100:.2f}%" if val_accuracy else "  Val Accuracy:   N/A")
    print(f"  Avg Variance:   {avg_variance:.4f}%")
    print(f"  Avg Entropy:    {avg_entropy:.3f} bits")
    print(f"  Top-1 Diversity: {top1_unique}/{len(all_preds)} boxes")
    
    return results


def main():
    # Test image
    test_image = '/home/nhan/facedia-research/dataset_optimized/images/train/211020112626840963676face.jpg'
    
    # Load detection model once
    print("Loading detection model...")
    load_detection_model('/home/nhan/facedia-research/api/models/detection/model.onnx')
    
    # Models to compare
    models = [
        ('Baseline (Current)', Path('/home/nhan/facedia-research/training_outputs/classification')),
        ('Focal Loss', Path('/home/nhan/facedia-research/training_outputs/classification_focal')),
        ('Mixup', Path('/home/nhan/facedia-research/training_outputs/classification_mixup')),
        ('Light Reg', Path('/home/nhan/facedia-research/training_outputs/classification_light')),
    ]
    
    results = []
    
    for name, model_path in models:
        if not model_path.exists():
            print(f"\n⚠️  {name}: Model not found at {model_path}")
            continue
        
        if not (model_path / 'model.tflite').exists():
            print(f"\n⚠️  {name}: model.tflite not found")
            continue
        
        result = test_model_variance(model_path, test_image, name)
        if result:
            results.append(result)
    
    # Comparison table
    print("\n" + "="*80)
    print("COMPARISON TABLE")
    print("="*80)
    
    if len(results) == 0:
        print("❌ No results to compare!")
        return
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Print table
    print(f"\n{'Model':<20} {'Val Acc%':<10} {'Variance%':<12} {'Entropy':<10} {'Diversity':<12} {'Status'}")
    print("-" * 80)
    
    # Find best
    best_variance = max(results, key=lambda x: x['avg_variance'])
    best_accuracy = max(results, key=lambda x: x['val_accuracy'] or 0)
    
    for r in results:
        val_acc_str = f"{r['val_accuracy']*100:.2f}" if r['val_accuracy'] else "N/A"
        
        status = []
        if r['name'] == best_variance['name']:
            status.append('Best Var')
        if r['val_accuracy'] and r['name'] == best_accuracy['name']:
            status.append('Best Acc')
        if r['avg_variance'] > 0.5:
            status.append('✅ Target')
        else:
            status.append('❌ Low')
        
        status_str = ', '.join(status)
        
        print(f"{r['name']:<20} {val_acc_str:<10} {r['avg_variance']:<12.4f} "
              f"{r['avg_entropy']:<10.3f} {r['top1_diversity']}/{r['num_boxes']:<9} {status_str}")
    
    # Recommendation
    print("\n" + "="*80)
    print("RECOMMENDATION")
    print("="*80)
    
    # Score each model
    scored = []
    for r in results:
        score = 0
        
        # Variance is primary (weight 50%)
        if r['avg_variance'] > 0.5:
            score += 50 * (r['avg_variance'] / 1.0)  # Normalize to 1.0
        else:
            score += 20 * (r['avg_variance'] / 0.5)  # Partial credit
        
        # Accuracy (weight 30%)
        if r['val_accuracy']:
            score += 30 * r['val_accuracy']
        
        # Diversity (weight 20%)
        diversity_ratio = r['top1_diversity'] / r['num_boxes']
        score += 20 * diversity_ratio
        
        scored.append((r['name'], score, r))
    
    scored.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\nRanking (by combined score):")
    for i, (name, score, r) in enumerate(scored):
        print(f"{i+1}. {name:<20} Score: {score:.1f}/100")
        if i == 0:
            print(f"   → RECOMMENDED for deployment")
    
    # Deployment instructions
    best_model = scored[0][2]
    print(f"\n💡 To deploy {scored[0][0]}:")
    print(f"   cd /home/nhan/facedia-research")
    print(f"   cp {best_model['model_path']}/model.tflite api/models/classification/")
    print(f"   cp {best_model['model_path']}/model_metadata.json api/models/classification/")
    print(f"   # Restart API or reload models")
    
    # Save comparison report
    report_path = Path('/home/nhan/facedia-research/training_outputs/experiments_comparison.json')
    with open(report_path, 'w') as f:
        json.dump({
            'results': results,
            'ranking': [(name, score) for name, score, _ in scored],
            'recommended': scored[0][0],
            'test_image': test_image
        }, f, indent=2)
    
    print(f"\n📊 Full report saved to: {report_path}")


if __name__ == '__main__':
    main()
