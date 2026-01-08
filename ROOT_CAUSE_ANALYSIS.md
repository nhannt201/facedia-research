# ROOT CAUSE ANALYSIS: Classification Variance Issue

## Problem
After training 3 different experiments (Focal Loss, Mixup, Light Regularization), **ALL models** still show **identical predictions** with **variance < 0.01%**.

## Root Cause Found ✅

**Detected crops are EXTREMELY SMALL**:
- Average crop size: **14.5 × 13.6 pixels**
- Smallest crop: **8 × 8 pixels** 
- Largest crop: **42 × 38 pixels**

**Upscaling destroys features**:
- Crops resized from ~14px → 224px = **15.5x upscale**
- At this scale, discriminative features are destroyed
- Model sees only heavily interpolated blurry patches
- All upscaled patches look similar → predictions identical

## Why Previous Approaches Failed

| Approach | Why It Failed |
|----------|---------------|
| Focal Loss | Loss function can't fix destroyed features |
| Mixup | Data augmentation can't create lost information |
| Light Regularization | Problem isn't overfitting, it's feature loss |
| EfficientNetV2B0 | Too large for 14px inputs, designed for 224px+ |

**The problem is NOT**:
- ❌ Over-regularization
- ❌ Label smoothing
- ❌ TFLite quantization (checked, not the issue)
- ❌ Dataset variety (checked, classes differ)

**The problem IS**:
- ✅ **Input resolution mismatch**: 14px → 224px = information loss

## Solutions Implemented

### Solution 1: Train with 96x96 Input ⚡ (RECOMMENDED)
```bash
# Currently training (PID 31705)
training_outputs/classification_small_96x96/
```

**Advantages**:
- Upscale factor: 14px → 96px = **6.9x** (vs 15.5x)
- Less feature destruction
- Uses MobileNetV3-Small (optimized for small objects)
- Lighter model (2.5M params vs 7M)

**Expected Results**:
- Variance increase: 0.01% → 1-3%
- Better discrimination for small crops
- Faster inference on edge devices

### Solution 2: Add Context Padding
```python
# In api/crop_with_context.py
crop_with_context(image, bbox, padding_factor=2.0)
```

**Advantages**:
- No retraining needed
- Includes surrounding context
- Effective crop size: 14px → 28px (2x) → 224px = 8x upscale
- Can use existing models

**Disadvantages**:
- May include non-acne regions
- Reduces specificity

### Solution 3: Multi-Scale Ensemble (Future)
Train 3 models and route by crop size:
- Small crops (< 30px) → 96x96 model
- Medium crops (30-100px) → 128x128 model  
- Large crops (> 100px) → 224x224 model

## Comparison with ML.NET

User mentioned ML.NET worked better. Possible reasons:

1. **ResNet architecture**: ML.NET often uses ResNet50/101
   - Different feature extraction than EfficientNet
   - May handle small inputs better

2. **Different preprocessing**: 
   - ML.NET may use different resize algorithm
   - Different normalization

3. **Model input size**:
   - ML.NET model may have been trained with smaller input (128x128?)
   - Better match for small crops

4. **Training data**:
   - ML.NET may have been trained on crops with padding
   - Or trained directly on detection dataset

## Timeline

| Time | Event |
|------|-------|
| 20:12-20:17 | Launched 3 experiments (Focal, Mixup, Light) |
| 20:34 | All experiments completed |
| 20:40 | Comparison showed NO improvement (variance ~0.01%) |
| 20:45 | **ROOT CAUSE FOUND**: Crops too small (14px avg) |
| 20:50 | Launched Solution 1: 96x96 MobileNetV3 training |
| ~22:30 | Expected completion of 96x96 model |

## Testing Plan

When 96x96 model completes:

```bash
# 1. Deploy model
cp training_outputs/classification_small_96x96/model.tflite api/models/classification/
cp training_outputs/classification_small_96x96/model_metadata.json api/models/classification/

# 2. Test variance
cd api && python test_real_image.py

# 3. Expected results
# Before: variance 0.01%, all boxes → same class
# After:  variance > 1.0%, boxes → different classes
```

## Lessons Learned

1. **Always analyze input data scale** before choosing architecture
2. **Model input size must match target object size**
3. **Extreme upscaling (> 10x) destroys discriminative features**
4. **Feature engineering > hyperparameter tuning** when scale is wrong
5. **Check data statistics first** before trying complex solutions

## References

- Diagnosis script: `scripts/diagnose_variance_issue.py`
- Small object training: `scripts/train_small_object_model.py`
- Context padding: `api/crop_with_context.py`
- Full analysis: `CLASSIFICATION_IMPROVEMENT_PLAN.md`
