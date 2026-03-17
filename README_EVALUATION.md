# FaceDia AI Models — Evaluation Report

> **Project**: FaceDia / Acnoryx — Vietnamese Acne Recognition  
> **Generated**: 2026-03-17  
> **Models Deployed To**: `/mnt/e/FaceDiaLabs/code/app/face_dia/android/app/src/main/assets/models/`

---

## Table of Contents
1. [Overview](#1-overview)
2. [Classification Model](#2-classification-model)
3. [Detection Model](#3-detection-model)
4. [Class Name Mapping](#4-class-name-mapping)
5. [Deployed File Locations](#5-deployed-file-locations)
6. [Overfitting Analysis](#6-overfitting-analysis)
7. [Model Size Optimization](#7-model-size-optimization)
8. [Recommendations for Further Training](#8-recommendations-for-further-training)

---

## 1. Overview

| Task | Model | Format | Size | Key Metric |
|------|-------|--------|------|-----------|
| Acne Classification | ResNet50 128×128 | TFLite FP16 (embedded) | 47 MB | 85.0% TFLite / 88.2% Keras |
| Acne Detection | YOLOv8m 896×896 | ONNX FP32 | 99 MB | mAP50 = 0.189 |

Both models are deployed and active in the Android mobile app.

---

## 2. Classification Model

### 2.1 Architecture & Training

| Parameter | Value |
|-----------|-------|
| Backbone | ResNet50 (ImageNet pretrained) |
| Input size | 128 × 128 × 3 |
| Classes | 9 (8 acne types + pore) |
| Training phases | 3 phases: 60 + 40 + 30 epochs |
| Loss function | Focal loss (γ=2.0) |
| Label smoothing | 0.05 |
| Dataset size | ~610 images (train/val split) |
| Preprocessing | **Embedded** — RGB→BGR + Caffe mean subtraction inside model |

### 2.2 Validation Results

| Metric | Keras model | TFLite FP16 (deployed) |
|--------|------------|------------------------|
| Accuracy | **88.19%** | **85.0%** |
| Top-1 error | 11.81% | 15.0% |
| Model size | 105 MB | 47 MB |

### 2.3 Per-Class Accuracy

| Index | Dataset Class | App Key | Vietnamese Name | Accuracy |
|-------|--------------|---------|----------------|----------|
| 0 | MunCam_MunBaNhon | `comedone` | Mụn cám / Mụn bã nhờn | **100%** |
| 1 | MunDauDen | `blackhead` | Mụn đầu đen | **94.1%** |
| 2 | MunDauTrang | `whitehead` | Mụn đầu trắng | 66.7% ⚠️ |
| 3 | MunDinhRau_DauDinh | `nodule` | Mụn đinh râu | **81.8%** |
| 4 | MunMu | `pustule` | Mụn mủ | **89.5%** |
| 5 | MunNotNang_MunBoc | `cyst` | Mụn nốt nang / Mụn bọc | 78.9% |
| 6 | MunThit | `skinTag` | Mụn thịt | 80.0% |
| 7 | MunTrungCa | `acne` | Mụn trứng cá | 63.6% ⚠️ |
| 8 | N_LoChanLong | `pore` | Lỗ chân lông | **100%** *(excluded from app output)* |

**Weak classes**: `whitehead` (66.7%) and `acne` (63.6%) — both have limited training samples and high visual similarity to adjacent classes.

### 2.4 Preprocessing Fix (Critical)

A preprocessing bug was discovered and fixed. The original Android code applied `R - 103.939` (wrong channel order). The correct Caffe preprocessing is `BGR` order: `B - 103.939, G - 116.779, R - 123.68`.

**Solution**: A new model file `model_embedded_fp16.tflite` was created with **embedded preprocessing layers**. The app now feeds raw RGB `[0–255]` float32 pixels with no external preprocessing. This improved TFLite accuracy from **~58% → 85%**.

---

## 3. Detection Model

### 3.1 Architecture & Training

| Parameter | Value |
|-----------|-------|
| Backbone | YOLOv8m (Medium) |
| Input size | 896 × 896 |
| Classes | 1 (`ance` — generic acne lesion) |
| Epochs trained | 114 (best at epoch 96) |
| Dataset — train | 7,369 images, ~38,509 annotations |
| Dataset — val | 1,842 images |
| Input format | CHW, normalized [0, 1], letterbox padding = 114 |
| Output shape | (1, 5, 16464) — [cx, cy, w, h, conf] × anchors |

### 3.2 Validation Results (Best Checkpoint — Epoch 96)

| Metric | Value |
|--------|-------|
| mAP50 | **0.1894** |
| mAP50-95 | 0.0652 |
| Precision | 0.3606 |
| Recall | 0.2492 |
| F1 (approx.) | 0.294 |

### 3.3 Training Curve Summary

| Phase | Epochs | Train Box Loss | mAP50 |
|-------|--------|---------------|-------|
| Start | 1–5 | 2.73 → 2.67 | ~0.137 |
| Mid | 37–43 | 2.65 → 2.62 | ~0.168 |
| Peak | ~96 | 2.51 | **0.189** |
| End | 110–114 | 2.42 → 2.41 | ~0.184 |

Training loss continued to slowly decrease after the mAP peak, but mAP plateaued — indicating the model converged within the capacity of the current dataset.

### 3.4 Performance Context

mAP50 = 0.189 is relatively low for a detection model. Context:
- Acne detection is a **fine-grained, small-object problem** where even state-of-the-art models on general benchmarks would score lower
- The dataset contains diverse illumination, zoom levels, and skin tones
- Single-class detection means precision/recall tradeoff is directly visible
- mAP50-95 = 0.065 shows bounding box localization is imprecise — typical for small clustered lesions

---

## 4. Class Name Mapping

The following mapping applies across all app components (AcneClassifier.kt, mlService.ts, en.ts, vi.ts, ResultScreen.tsx, ScanHistoryList.tsx):

| Model Index | Dataset Folder | App Key | English Display | Vietnamese Display |
|-------------|---------------|---------|----------------|--------------------|
| 0 | MunCam_MunBaNhon | `comedone` | Comedone (Clogged pore) | Mụn cám / Mụn bã nhờn |
| 1 | MunDauDen | `blackhead` | Blackhead | Mụn đầu đen |
| 2 | MunDauTrang | `whitehead` | Whitehead | Mụn đầu trắng |
| 3 | MunDinhRau_DauDinh | `nodule` | Nodule / Blind pimple | Mụn đinh râu |
| 4 | MunMu | `pustule` | Pustule | Mụn mủ |
| 5 | MunNotNang_MunBoc | `cyst` | Cystic Acne | Mụn nốt nang / Mụn bọc |
| 6 | MunThit | `skinTag` | Skin Tag | Mụn thịt |
| 7 | MunTrungCa | `acne` | Acne Vulgaris | Mụn trứng cá |
| 8 | N_LoChanLong | `pore` | Enlarged Pore *(excluded)* | Lỗ chân lông *(excluded)* |

---

## 5. Deployed File Locations

### Research outputs
```
training_outputs/classification_v2/
  model_embedded_fp16.tflite   — 47 MB, deployed classification model
  best_model.keras             — 105 MB, Keras source model (for retraining)
  model_metadata.json          — training config and metrics

training_outputs/detection_v2/
  model.onnx                   — 99 MB, deployed detection model (FP32)
  model_int8.onnx              — 25 MB, INT8 quantized (use with caution, diff=22.49)
  weights/best.pt              — PyTorch checkpoint (for retraining)
  results.csv                  — per-epoch training metrics
```

### Mobile app assets
```
android/app/src/main/assets/models/
  classification/model.tflite  — 47 MB TFLite FP16 (embedded preprocessing)
  detection/model.onnx         — 99 MB ONNX FP32
```

---

## 6. Overfitting Analysis

### Classification
- Val accuracy: 88.2% vs ~92% train accuracy → **mild overfitting** (~4% gap)
- Root cause: small dataset (~610 images for 9 classes ≈ 68 per class average)
- Mitigations applied: focal loss, label smoothing (0.05), augmentation, 3-phase fine-tuning
- **Verdict**: model is well-regularized given dataset size; no severe overfitting

### Detection
Val loss was only logged for the first 43 epochs. During those epochs:

| Epoch | Train Loss | Val Loss | Gap |
|-------|-----------|---------|-----|
| 14 | 2.678 | 2.580 | +0.098 |
| 22 | 2.665 | 2.578 | +0.087 |
| 38–39 | 2.607 | 2.576 | +0.031 |
| 43 | 2.618 | 2.589 | +0.029 |

The train/val loss gap is **small and decreasing** — no overfitting signal. After epoch 43, mAP continues to improve until epoch 96, then plateaus. Training loss at epoch 114 (2.41) is still slightly lower than epoch 96 (2.51), but mAP no longer improves.

**Verdict**: **No classic overfitting**. The plateau is dataset-capacity-limited — the model has learned all it can from the current data distribution. More training epochs alone will not improve mAP.

---

## 7. Model Size Optimization

### Detection (current: 99 MB FP32 ONNX)

| Option | Size | Status | Notes |
|--------|------|--------|-------|
| FP32 ONNX (current) | 99 MB | ✅ Working | Full precision, safe |
| FP16 ONNX (`model_fp16.onnx`) | 50 MB | ✅ Validated | FP32 I/O interface, FP16 internal weights. Max diff vs FP32 = 0.29 (0.03% relative). **Ready to deploy.** |
| INT8 ONNX | 25 MB | ⚠️ Caution | mAP impact unknown (max output diff = 22.49); needs mAP validation before deployment |
| Switch to YOLOv8s | ~22 MB | Option | ~10-15% lower mAP, 4× smaller |
| Switch to YOLOv8n | ~6 MB | Option | Lower mAP but suitable for edge/low-RAM devices |

**Why is the model 99 MB?** YOLOv8m has ~25.9 million parameters × 4 bytes (float32) ≈ 104 MB raw. ONNX format compresses slightly → 99 MB.

### Classification (current: 47 MB FP16 TFLite)

ResNet50 has ~23.5M parameters. FP16 at ~2 bytes each ≈ 47 MB. This is expected. To reduce further: use MobileNetV3-Large (~15 MB) at the cost of ~5-8% accuracy loss.

---

## 8. Recommendations for Further Training

### Classification (Priority: Medium)
The model performs well (85% TFLite), but two classes underperform:

1. **Add more data** for `whitehead` and `acne` classes (currently ~30-40 images each)
2. **Data augmentation**: more aggressive flipping, saturation, HSV jitter to compensate for small class sizes
3. **Class-weighted loss**: increase the focal loss weight for weak classes (γ or α parameter)
4. **Consider EfficientNetB1** (128×128 friendly, slightly higher capacity than ResNet50 at this input size)

### Detection (Priority: High)
mAP50 = 0.189 leaves significant room for improvement:

1. **More annotated data** — the single biggest lever. Target 15,000+ train images (currently 7,369)
2. **Multi-scale training** (`--multi-scale` flag) — helps detect acne at varied zoom levels
3. **Increase input resolution** to 1280×1280 for small/fine lesions (increases VRAM requirement ~2×)
4. **Try YOLOv8l or YOLO11m** — larger backbone with the same dataset may extract better features
5. **Adjust confidence threshold** in the app — current threshold may be too high; experiment with 0.15–0.25 to improve recall
6. **Consider multi-class detection** — detect each acne type as its own YOLO class rather than using a separate classifier; this unifies the pipeline (requires re-labeling with 8 class IDs)
7. **Augmentation**: add `copy_paste` augmentation (YOLO supports it) to synthetically increase rare lesion instances

### Pipeline Improvement (Priority: Long-term)
The current two-stage pipeline (detect → classify crop) is correct but introduces compounding errors. A unified end-to-end model (YOLO with 8 classes) trained on the full labeled dataset would be more accurate and efficient.

---

## Environment

| Component | Value |
|-----------|-------|
| GPU | NVIDIA RTX 3060 Laptop 6 GB VRAM |
| Platform | WSL2 on Windows 11 |
| Framework (classification) | TensorFlow/Keras 2.x |
| Framework (detection) | Ultralytics YOLOv8 |
| Python environment | `/home/nhan/facedia-research/.venv/` |
