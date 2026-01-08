#!/usr/bin/env python3
"""
Solution: Train Classification Model for Small Objects
======================================================

ROOT CAUSE: Detected crops are 8-42 pixels, average 14px
            Upscaling 15x to 224x224 destroys discriminative features!

SOLUTION: Train with 96x96 input size + MobileNetV3-Small architecture
          Optimized for small objects, less upscaling (7x vs 15x)
"""

import argparse
import sys
import shutil
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from datetime import datetime


def create_small_object_model(
    img_size=(96, 96),
    num_classes=9,
    dropout_rate=0.25
):
    """
    Create model optimized for SMALL objects (< 50px).
    
    Uses MobileNetV3-Small:
    - Lighter weight (2.5M params vs 7M for EfficientNetV2B0)
    - Better for small resolution inputs
    - Designed for mobile/edge devices
    """
    # MobileNetV3-Small base
    base_model = keras.applications.MobileNetV3Small(
        include_top=False,
        weights='imagenet',
        input_shape=(*img_size, 3),
        minimalistic=False  # Use full version
    )
    base_model.trainable = False
    
    # Lightweight head for small objects
    inputs = keras.Input(shape=(*img_size, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    # Simpler head - less risk of overfitting on small dataset
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate * 0.8)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    
    return model, base_model


def train_small_object_model(
    dataset_path: Path,
    output_dir: Path,
    epochs=50,
    fine_tune_epochs=30,
    batch_size=32,
    img_size=(96, 96),
    use_focal_loss=True
):
    """Train model optimized for small crops."""
    
    print("\n" + "="*80)
    print("TRAINING MODEL FOR SMALL OBJECTS (96x96)")
    print("="*80)
    
    log_file = output_dir / 'training.log'
    
    def log(msg):
        print(msg)
        with open(log_file, 'a') as f:
            f.write(msg + '\n')
    
    log(f"Start time: {datetime.now()}")
    log(f"Input size: {img_size}")
    log(f"Target: 8-42px crops → {img_size[0]}x upscale (was 15x)")
    
    # Prepare dataset
    log("\nPreparing dataset...")
    train_dir = output_dir / 'prepared_dataset' / 'train'
    val_dir = output_dir / 'prepared_dataset' / 'val'
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    class_names = []
    class_counts = {}
    
    for class_dir in sorted(dataset_path.iterdir()):
        if not class_dir.is_dir():
            continue
        
        class_name = class_dir.name
        class_names.append(class_name)
        
        images = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.jpeg')) + list(class_dir.glob('*.png'))
        
        if len(images) == 0:
            continue
        
        np.random.seed(42)
        np.random.shuffle(images)
        split_idx = int(len(images) * 0.8)
        train_images = images[:split_idx]
        val_images = images[split_idx:]
        
        (train_dir / class_name).mkdir(exist_ok=True)
        (val_dir / class_name).mkdir(exist_ok=True)
        
        for img in train_images:
            shutil.copy2(img, train_dir / class_name / img.name)
        for img in val_images:
            shutil.copy2(img, val_dir / class_name / img.name)
        
        class_counts[class_name] = {'train': len(train_images), 'val': len(val_images)}
        log(f"  {class_name}: {len(train_images)} train, {len(val_images)} val")
    
    num_classes = len(class_names)
    log(f"\nTotal classes: {num_classes}")
    
    # Calculate class weights
    train_counts = [class_counts[c]['train'] for c in class_names]
    total_train = sum(train_counts)
    class_weights = {i: total_train / (num_classes * count) for i, count in enumerate(train_counts)}
    log(f"Class weights: {class_weights}")
    
    # Data generators - MODERATE augmentation for small size
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v3.preprocess_input,
        rotation_range=20,  # Less rotation for small images
        width_shift_range=0.15,
        height_shift_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='reflect'
    )
    
    val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v3.preprocess_input
    )
    
    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )
    
    val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    # Create model
    log("\nCreating MobileNetV3-Small model...")
    model, base_model = create_small_object_model(
        img_size=img_size,
        num_classes=num_classes,
        dropout_rate=0.25
    )
    
    # Focal loss for hard examples
    if use_focal_loss:
        log("Using Focal Loss (alpha=0.25, gamma=2.0)...")
        from keras import ops
        
        def focal_loss(alpha=0.25, gamma=2.0):
            def loss(y_true, y_pred):
                epsilon = 1e-7
                y_pred = ops.clip(y_pred, epsilon, 1.0 - epsilon)
                cross_entropy = -y_true * ops.log(y_pred)
                pt = y_true * y_pred + (1 - y_true) * (1 - y_pred)
                focal_weight = ops.power(1.0 - pt, gamma)
                focal_cross_entropy = alpha * focal_weight * cross_entropy
                return ops.sum(focal_cross_entropy, axis=-1)
            return loss
        
        loss_fn = focal_loss(alpha=0.25, gamma=2.0)
    else:
        log("Using Categorical Crossentropy (label_smoothing=0.05)...")
        loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=0.05)
    
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.0001),
        loss=loss_fn,
        metrics=['accuracy']
    )
    
    model.summary(print_fn=log)
    
    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(output_dir / 'best_model.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=20,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.TensorBoard(log_dir=str(output_dir / 'logs'))
    ]
    
    # Phase 1: Train top layers
    log(f"\n{'='*80}")
    log(f"PHASE 1: Training top layers ({epochs} epochs)")
    log(f"{'='*80}")
    
    history1 = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )
    
    # Phase 2: Fine-tune
    log(f"\n{'='*80}")
    log(f"PHASE 2: Fine-tuning ({fine_tune_epochs} epochs)")
    log(f"{'='*80}")
    
    base_model.trainable = True
    
    # Unfreeze last 20 layers of MobileNetV3
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    
    log(f"Unfreezing last 20 layers")
    
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-5, weight_decay=0.0001),
        loss=loss_fn,
        metrics=['accuracy']
    )
    
    history2 = model.fit(
        train_gen,
        epochs=epochs + fine_tune_epochs,
        initial_epoch=len(history1.history['loss']),
        validation_data=val_gen,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )
    
    # Final evaluation
    log("\n" + "="*80)
    log("FINAL EVALUATION")
    log("="*80)
    
    val_loss, val_acc = model.evaluate(val_gen, verbose=1)
    log(f"Validation Accuracy: {val_acc*100:.2f}%")
    log(f"Validation Loss: {val_loss:.4f}")
    
    # Save artifacts
    with open(output_dir / 'class_names.txt', 'w') as f:
        for name in class_names:
            f.write(f"{name}\n")
    
    # Export to TFLite
    log("\nExporting to TFLite...")
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    tflite_path = output_dir / 'model.tflite'
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    log(f"  Standard TFLite: {tflite_path} ({len(tflite_model)/1024/1024:.2f} MB)")
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_fp16 = converter.convert()
    tflite_fp16_path = output_dir / 'model_fp16.tflite'
    with open(tflite_fp16_path, 'wb') as f:
        f.write(tflite_fp16)
    log(f"  FP16 TFLite: {tflite_fp16_path} ({len(tflite_fp16)/1024/1024:.2f} MB)")
    
    # Save metadata
    metadata = {
        'class_names': class_names,
        'class_labels': {name: name for name in class_names},
        'num_classes': num_classes,
        'image_size': list(img_size),
        'experiment': 'small_object_96x96',
        'model': 'MobileNetV3-Small',
        'use_focal_loss': use_focal_loss,
        'target_crop_size': '8-42px (avg 14px)',
        'upscale_factor': f'{img_size[0]/14:.1f}x (was 15x with 224x224)',
        'dropout': 0.25,
        'val_accuracy': float(val_acc),
        'val_loss': float(val_loss)
    }
    
    import json
    with open(output_dir / 'model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    log(f"\nTraining complete! End time: {datetime.now()}")
    
    return model, history1, history2


def main():
    parser = argparse.ArgumentParser(description='Train Model for Small Objects')
    parser.add_argument('--dataset', type=str,
                        default='/mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW',
                        help='Path to classification dataset')
    parser.add_argument('--output', type=str,
                        default='training_outputs/classification_small_96x96',
                        help='Output directory')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs for phase 1')
    parser.add_argument('--fine-tune-epochs', type=int, default=30,
                        help='Number of fine-tuning epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--img-size', type=int, default=96,
                        help='Image size (will be size x size)')
    parser.add_argument('--no-focal', action='store_true',
                        help='Use categorical crossentropy instead of focal loss')
    
    args = parser.parse_args()
    
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"❌ Dataset not found: {dataset_path}")
        sys.exit(1)
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n🚀 Training Model for Small Objects")
    print(f"   Input size: {args.img_size}x{args.img_size}")
    print(f"   Target crops: 8-42px (avg 14px)")
    print(f"   Upscale factor: {args.img_size/14:.1f}x (was 15x)")
    print(f"   Model: MobileNetV3-Small")
    print(f"   Loss: {'Focal Loss' if not args.no_focal else 'Categorical CE'}")
    
    model, hist1, hist2 = train_small_object_model(
        dataset_path=dataset_path,
        output_dir=output_dir,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        img_size=(args.img_size, args.img_size),
        use_focal_loss=not args.no_focal
    )
    
    print("\n✅ Training complete!")
    print(f"\nTest with:")
    print(f"  cp {output_dir}/model.tflite api/models/classification/")
    print(f"  cd api && python test_real_image.py")


if __name__ == '__main__':
    main()
