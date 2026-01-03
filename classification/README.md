# FaceDia Classification Training

Script training image classification model cho phân loại mụn da.

## Requirements

```bash
pip install tensorflow numpy pillow scikit-learn matplotlib
```

## Dataset Structure

Dataset nên được tổ chức theo cấu trúc folder, mỗi folder là một class:

```
AnceSkin_Dataset_NEW/
├── MunCam_MunBaNhon/    # 91 images
├── MunDauDen/           # 82 images
├── MunDauTrang/         # 58 images
├── MunDinhRau_DauDinh/  # 51 images
├── MunMu/               # 91 images
├── MunNotNang_MunBoc/   # 94 images
├── MunThit/             # 49 images
├── MunTrungCa/          # 54 images
└── N_LoChanLong/        # 41 images
```

## Training

### Basic Training

```bash
python scripts/train_classifier.py \
    --dataset "/mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW"
```

### Full Options

```bash
python scripts/train_classifier.py \
    --dataset "/mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW" \
    --model mobilenetv2 \
    --epochs 30 \
    --fine-tune-epochs 15 \
    --batch-size 16 \
    --learning-rate 0.001 \
    --output-name "my_model"
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset`, `-d` | `/mnt/e/.../AnceSkin_Dataset_NEW` | Path to dataset |
| `--model`, `-m` | `mobilenetv2` | Base model: `mobilenetv2` or `efficientnetv2b0` |
| `--epochs`, `-e` | `30` | Initial training epochs |
| `--fine-tune-epochs`, `-f` | `15` | Fine-tune epochs |
| `--batch-size`, `-b` | `16` | Batch size |
| `--learning-rate`, `-lr` | `0.001` | Initial learning rate |
| `--output-name`, `-o` | Auto | Output model name |

## Output

Training sẽ tạo ra các files trong `models/`:

```
models/skin_classifier_mobilenetv2_20260103_123456/
├── saved_model/              # TensorFlow SavedModel
├── model.tflite              # Standard TFLite model
├── model_fp16.tflite         # FP16 quantized (for Pi 4)
├── model_metadata.json       # Class names & config
├── class_names.txt           # List of classes
├── training_history.png      # Training plots
└── best_model.keras          # Best checkpoint
```

## Testing Model

```bash
python scripts/test_classifier.py \
    --model models/skin_classifier_*/model.tflite \
    --metadata models/skin_classifier_*/model_metadata.json \
    path/to/test_image.jpg
```

## Model Comparison

| Model | Size | Accuracy | Pi 4 Speed |
|-------|------|----------|------------|
| MobileNetV2 | ~10MB | Good | Fast (~50ms) |
| EfficientNetV2B0 | ~20MB | Better | Slower (~100ms) |

Recommend: **MobileNetV2** for Raspberry Pi 4 deployment.
