#!/usr/bin/env python3
"""
Script để training image classification model cho phân loại mụn da.
Sử dụng MobileNetV2/EfficientNetV2 - tối ưu cho Raspberry Pi 4.

Dataset path mặc định: /mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW
Output: TFLite model có thể chạy trên ARM (Pi 4)
"""

import os
import sys
import argparse
import shutil
from pathlib import Path
from datetime import datetime

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2, EfficientNetV2B0
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Constants
DEFAULT_DATASET_PATH = "/mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW"
OUTPUT_DIR = Path(__file__).parent.parent / "models"
IMG_SIZE = (224, 224)  # MobileNetV2 default input size
BATCH_SIZE = 16  # Smaller batch for limited memory during training

# Class labels mapping (giữ nguyên theo .NET backend)
CLASS_LABELS = {
    "MunCam_MunBaNhon": "Mụn cám/Mụn bã nhờn",
    "MunDauDen": "Mụn đầu đen",
    "MunDauTrang": "Mụn đầu trắng",
    "MunDinhRau_DauDinh": "Mụn đỉnh râu/Đầu đỉnh",
    "MunMu": "Mụn mủ",
    "MunNotNang_MunBoc": "Mụn nốt nang/Mụn bọc",
    "MunThit": "Mụn thịt",
    "MunTrungCa": "Mụn trứng cá",
    "N_LoChanLong": "Lỗ chân lông"
}


def setup_gpu():
    """Setup GPU memory growth để tránh chiếm hết VRAM"""
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"Found {len(gpus)} GPU(s), enabled memory growth")
        except RuntimeError as e:
            print(f"GPU setup error: {e}")
    else:
        print("No GPU found, using CPU")


def prepare_dataset(dataset_path: str, output_dir: Path, test_split: float = 0.2):
    """
    Chuẩn bị dataset theo format train/val structure.
    Copy và chia dataset từ nguồn sang output folder.
    """
    src = Path(dataset_path)
    if not src.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    
    # Create output structure
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    
    # Clean existing
    for d in [train_dir, val_dir]:
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    
    # Process each class
    class_counts = {}
    for class_folder in src.iterdir():
        if not class_folder.is_dir():
            continue
        
        class_name = class_folder.name
        if class_name.startswith('.'):
            continue
            
        # Get all images
        images = list(class_folder.glob("*.jpg")) + \
                list(class_folder.glob("*.jpeg")) + \
                list(class_folder.glob("*.png"))
        
        if len(images) < 2:
            print(f"Skipping {class_name}: not enough images ({len(images)})")
            continue
        
        # Split train/val
        train_imgs, val_imgs = train_test_split(
            images, 
            test_size=test_split, 
            random_state=42
        )
        
        # Create class folders
        (train_dir / class_name).mkdir(exist_ok=True)
        (val_dir / class_name).mkdir(exist_ok=True)
        
        # Copy files
        for img in train_imgs:
            shutil.copy2(img, train_dir / class_name / img.name)
        for img in val_imgs:
            shutil.copy2(img, val_dir / class_name / img.name)
        
        class_counts[class_name] = {
            'train': len(train_imgs),
            'val': len(val_imgs),
            'total': len(images)
        }
        print(f"  {class_name}: {len(train_imgs)} train, {len(val_imgs)} val")
    
    return train_dir, val_dir, class_counts


def create_model(num_classes: int, base_model: str = "mobilenetv2", fine_tune_layers: int = 20):
    """
    Tạo model classification với transfer learning.
    
    Args:
        num_classes: Số lượng class
        base_model: "mobilenetv2" hoặc "efficientnetv2b0"
        fine_tune_layers: Số layer cuối để fine-tune
    """
    # Load base model
    if base_model == "mobilenetv2":
        base = MobileNetV2(
            input_shape=(*IMG_SIZE, 3),
            include_top=False,
            weights='imagenet'
        )
        preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input
    elif base_model == "efficientnetv2b0":
        base = EfficientNetV2B0(
            input_shape=(*IMG_SIZE, 3),
            include_top=False,
            weights='imagenet'
        )
        preprocess_input = tf.keras.applications.efficientnet_v2.preprocess_input
    else:
        raise ValueError(f"Unknown base model: {base_model}")
    
    # Freeze base layers first
    base.trainable = False
    
    # Build model
    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(x)
    
    model = keras.Model(inputs, outputs)
    
    return model, base, preprocess_input


def create_data_generators(train_dir: Path, val_dir: Path, batch_size: int = BATCH_SIZE):
    """
    Tạo data generators với augmentation cho training.
    """
    # Training với augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        brightness_range=[0.8, 1.2]
    )
    
    # Validation chỉ rescale
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )
    
    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_generator, val_generator


def train_model(
    dataset_path: str = DEFAULT_DATASET_PATH,
    base_model: str = "mobilenetv2",
    epochs: int = 50,
    fine_tune_epochs: int = 20,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = 1e-3,
    fine_tune_lr: float = 1e-5,
    output_name: str = None
):
    """
    Training pipeline chính.
    """
    print("=" * 60)
    print("SKIN CLASSIFICATION MODEL TRAINING")
    print("=" * 60)
    
    setup_gpu()
    
    # Prepare output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_name is None:
        output_name = f"skin_classifier_{base_model}_{timestamp}"
    
    run_dir = OUTPUT_DIR / output_name
    run_dir.mkdir(parents=True, exist_ok=True)
    
    dataset_dir = OUTPUT_DIR / "prepared_dataset"
    
    # Prepare dataset
    print("\n[1/5] Preparing dataset...")
    train_dir, val_dir, class_counts = prepare_dataset(
        dataset_path, 
        dataset_dir,
        test_split=0.2
    )
    
    num_classes = len(class_counts)
    class_names = sorted(class_counts.keys())
    
    print(f"\nClasses ({num_classes}):")
    for name in class_names:
        counts = class_counts[name]
        print(f"  - {name}: {counts['total']} images")
    
    # Save class names
    with open(run_dir / "class_names.txt", "w") as f:
        for name in class_names:
            f.write(f"{name}\n")
    
    # Create data generators
    print("\n[2/5] Creating data generators...")
    train_gen, val_gen = create_data_generators(train_dir, val_dir, batch_size)
    
    # Create model
    print(f"\n[3/5] Creating model ({base_model})...")
    model, base, preprocess_fn = create_model(num_classes, base_model)
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(
            str(run_dir / "best_model.keras"),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        TensorBoard(log_dir=str(run_dir / "logs"))
    ]
    
    # Phase 1: Train top layers
    print(f"\n[4/5] Training top layers ({epochs} epochs)...")
    history1 = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    # Phase 2: Fine-tune
    print(f"\n[5/5] Fine-tuning ({fine_tune_epochs} epochs)...")
    
    # Unfreeze some base layers
    base.trainable = True
    fine_tune_at = len(base.layers) - 20
    for layer in base.layers[:fine_tune_at]:
        layer.trainable = False
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=fine_tune_lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    total_epochs = epochs + fine_tune_epochs
    history2 = model.fit(
        train_gen,
        epochs=total_epochs,
        initial_epoch=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    # Combine histories
    history = {}
    for key in history1.history:
        history[key] = history1.history[key] + history2.history[key]
    
    # Save training history
    plot_training_history(history, run_dir / "training_history.png")
    
    # Evaluate final model
    print("\n" + "=" * 60)
    print("EVALUATION")
    print("=" * 60)
    
    val_loss, val_acc = model.evaluate(val_gen, verbose=1)
    print(f"\nFinal Validation Accuracy: {val_acc*100:.2f}%")
    print(f"Final Validation Loss: {val_loss:.4f}")
    
    # Save model
    print("\nSaving models...")
    
    # Keras format
    model.save(run_dir / "model.keras")
    
    # Export to TFLite (optimized for Pi 4)
    export_to_tflite(model, run_dir, class_names)
    
    print("\n" + "=" * 60)
    print(f"Training complete! Models saved to: {run_dir}")
    print("=" * 60)
    
    return model, history, run_dir


def export_to_tflite(model, output_dir: Path, class_names: list):
    """
    Export model sang TFLite format tối ưu cho Raspberry Pi 4.
    """
    print("\nExporting to TFLite...")
    
    # Standard TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    
    tflite_path = output_dir / "model.tflite"
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    print(f"  Standard TFLite: {tflite_path} ({len(tflite_model)/1024/1024:.2f} MB)")
    
    # Quantized TFLite (INT8) for better Pi 4 performance
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]  # FP16 quantization
    tflite_model_quant = converter.convert()
    
    tflite_quant_path = output_dir / "model_fp16.tflite"
    with open(tflite_quant_path, "wb") as f:
        f.write(tflite_model_quant)
    print(f"  FP16 Quantized: {tflite_quant_path} ({len(tflite_model_quant)/1024/1024:.2f} MB)")
    
    # Create metadata file
    metadata = {
        "model_name": "skin_classifier",
        "input_shape": [1, *IMG_SIZE, 3],
        "input_dtype": "float32",
        "output_shape": [1, len(class_names)],
        "class_names": class_names,
        "class_labels": {name: CLASS_LABELS.get(name, name) for name in class_names},
        "preprocessing": "normalize_0_1"  # divide by 255
    }
    
    import json
    with open(output_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    print(f"  Metadata: {output_dir / 'model_metadata.json'}")


def plot_training_history(history: dict, save_path: Path):
    """Plot và save training history."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    axes[0].plot(history['accuracy'], label='Train Accuracy')
    axes[0].plot(history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Loss
    axes[1].plot(history['loss'], label='Train Loss')
    axes[1].plot(history['val_loss'], label='Val Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training history plot saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Train skin classification model")
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default=DEFAULT_DATASET_PATH,
        help=f"Path to dataset (default: {DEFAULT_DATASET_PATH})"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        choices=["mobilenetv2", "efficientnetv2b0"],
        default="mobilenetv2",
        help="Base model architecture (default: mobilenetv2)"
    )
    parser.add_argument(
        "--epochs", "-e",
        type=int,
        default=30,
        help="Number of epochs for initial training (default: 30)"
    )
    parser.add_argument(
        "--fine-tune-epochs", "-f",
        type=int,
        default=15,
        help="Number of fine-tune epochs (default: 15)"
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=BATCH_SIZE,
        help=f"Batch size (default: {BATCH_SIZE})"
    )
    parser.add_argument(
        "--learning-rate", "-lr",
        type=float,
        default=1e-3,
        help="Initial learning rate (default: 0.001)"
    )
    parser.add_argument(
        "--output-name", "-o",
        type=str,
        default=None,
        help="Output model name (default: auto-generated with timestamp)"
    )
    
    args = parser.parse_args()
    
    train_model(
        dataset_path=args.dataset,
        base_model=args.model,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        output_name=args.output_name
    )


if __name__ == "__main__":
    main()
