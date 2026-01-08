# Classification Training Experiments - Summary

## Current Status

**Date**: January 8, 2026  
**Objective**: Improve classification model discrimination - reduce identical predictions across different image regions

### Problem Confirmed
- **Baseline model** predicts nearly identical scores for all detected boxes
- **Variance**: std < 0.02% across ALL 9 classes (extremely low!)
- **Example**: 8 different boxes → ALL predict class_7 (35.85-35.89%)
- **Root cause**: Over-regularization (dropout 0.4+0.4+0.3, L2 0.01, label smoothing 0.1)

---

## Running Experiments

### ✅ Experiment 1: **Focal Loss + Reduced Regularization**
- **Status**: ⏳ Training (PID 11433)
- **Output**: `training_outputs/classification_focal/`
- **Monitor**: `tail -f training_logs/focal_experiment.log`

**Changes**:
- Focal Loss (alpha=0.25, gamma=2.0) instead of Categorical Crossentropy
- Dropout: 0.4 → 0.2, removed 3rd dropout layer
- L2 reg: 0.01 → 0.005
- Label smoothing: 0.1 → 0.0 (focal loss handles it)
- Weight decay: 0.0001 → 0.00005

**Expected**:
- Variance increase from <0.02% → >0.5% (25x improvement)
- More confident predictions on clear examples
- Focus on hard-to-classify samples

---

### ✅ Experiment 3: **Mixup + Minimal Regularization**
- **Status**: ⏳ Training (PID 10270) - Epoch 1/40
- **Output**: `training_outputs/classification_mixup/`
- **Monitor**: `tail -f training_logs/mixup_experiment.log`

**Changes**:
- Mixup data augmentation (alpha=0.2)
- NO label smoothing (mixup provides similar effect)
- Dropout: [0.2, removed, removed]
- Reduced spatial augmentation (rotation 30→15, zoom 0.3→0.15)
- Categorical Crossentropy loss

**Expected**:
- Better generalization through synthetic data mixing
- Smoother decision boundaries
- Good variance without focal loss

---

### ✅ Experiment 4: **Light Regularization Only**
- **Status**: ⏳ Training (PID 10577) - Epoch 1/40
- **Output**: `training_outputs/classification_light/`
- **Monitor**: `tail -f training_logs/light_experiment.log`

**Changes**:
- Keep original loss (Categorical Crossentropy)
- Label smoothing: 0.1 → 0.03 (lighter)
- Dropout: [0.4, 0.4, 0.3] → [0.2, 0.2, 0.0]
- L2 reg: 0.01 → 0.005
- SAME augmentation as baseline

**Expected**:
- Moderate variance improvement
- Closer to baseline accuracy
- Safe option if focal/mixup fail

---

### ❌ Experiment 2: Temperature Scaling
- **Status**: ⚠️ Skipped - TFLite model compatibility issues
- **Alternative**: Can be applied post-training on best model

---

## Timeline

| Time | Status |
|------|--------|
| 20:12 | Mixup started (PID 10270) |
| 20:13 | Light Reg started (PID 10577) |
| 20:14 | Focal Loss started (PID 11433, fixed Keras API) |
| 20:15 | All 3 experiments running (Epoch 1/40) |
| ~21:45 | Estimated Phase 1 completion (40 epochs) |
| ~22:15 | Estimated Phase 2 completion (20 fine-tune epochs) |
| ~22:30 | Run comparison script, deploy best model |

**ETA**: ~2 hours per experiment (running parallel)

---

## Next Steps (When Complete)

### 1. Compare All Models
```bash
cd /home/nhan/facedia-research
python scripts/compare_experiments.py
```

This will:
- Test each model on same real image
- Measure variance, entropy, diversity
- Rank models by combined score
- Recommend best for deployment

### 2. Deploy Best Model
```bash
# Example for Focal Loss (if it wins)
cp training_outputs/classification_focal/model.tflite api/models/classification/
cp training_outputs/classification_focal/model_metadata.json api/models/classification/

# Test with real image
cd api && python test_real_image.py
```

### 3. Validation Criteria

**PASS** if any model achieves:
- ✅ Avg variance > 0.5% (current: <0.02%)
- ✅ Top-1 diversity >= 3/8 boxes (current: 1/8)
- ✅ Val accuracy >= 68% (allow 5% drop from baseline 72.88%)

**BONUS** if achieves:
- 🎯 Avg variance > 1.0%
- 🎯 Top-1 diversity >= 5/8 boxes
- 🎯 Val accuracy >= 70%

---

## Monitoring Commands

```bash
# Check all training status
bash scripts/monitor_experiments.sh

# Individual logs
tail -f training_logs/focal_experiment.log
tail -f training_logs/mixup_experiment.log  
tail -f training_logs/light_experiment.log

# Check GPU usage
nvidia-smi -l 2

# Kill all if needed
pkill -f experimental_training.py
```

---

## Files Created

### Scripts
- `scripts/experimental_training.py` - Main training script with 3 experiments
- `scripts/compare_experiments.py` - Post-training comparison
- `scripts/monitor_experiments.sh` - Real-time monitoring
- `api/test_real_image.py` - Variance testing on real images
- `api/test_temperature_scaling.py` - Temperature calibration (backup option)

### Documentation
- `CLASSIFICATION_IMPROVEMENT_PLAN.md` - Full analysis & 5 experiment designs
- `EXPERIMENTS_SUMMARY.md` - This file

### Outputs (in progress)
- `training_outputs/classification_focal/` - Focal Loss model
- `training_outputs/classification_mixup/` - Mixup model
- `training_outputs/classification_light/` - Light Reg model
- `training_logs/focal_experiment.log` - Training logs
- `training_logs/mixup_experiment.log` - Training logs
- `training_logs/light_experiment.log` - Training logs

---

## Expected Results Comparison

| Metric | Baseline | Focal Loss | Mixup | Light Reg |
|--------|----------|------------|-------|-----------|
| Val Accuracy | 72.88% | 68-72% | 68-72% | 70-73% |
| Avg Variance | <0.02% | 0.5-1.5% | 0.3-0.8% | 0.2-0.5% |
| Top-1 Diversity | 1/8 | 4-6/8 | 3-5/8 | 2-4/8 |
| Training Time | 2h | 2h | 2h | 2h |
| Risk | Low | Medium | Medium | Low |

**Recommendation Likelihood**:
1. **Focal Loss** (65% chance) - Most direct fix for hard examples
2. **Mixup** (25% chance) - Good for small datasets
3. **Light Reg** (10% chance) - Safe fallback

---

## Troubleshooting

### If variance still low after experiments:
1. Try Focal Loss + Mixup combination
2. Increase gamma in focal loss (2.0 → 3.0)
3. Add more training data (collect 200+ more images)
4. Try stronger base model (EfficientNetV2-B1)

### If accuracy drops too much:
1. Use Light Reg (safest option)
2. Reduce focal gamma (2.0 → 1.5)
3. Increase dropout slightly (0.2 → 0.25)
4. Add back label smoothing (0.0 → 0.02)

### If training crashes:
- Check GPU memory: `nvidia-smi`
- Reduce batch size: `--batch-size 16`
- Use CPU: set `CUDA_VISIBLE_DEVICES=""`

---

## Contact & Questions

All experiments configured and launched simultaneously for maximum efficiency.
Results will be available in ~2 hours.

Check status anytime: `bash scripts/monitor_experiments.sh`
