#!/usr/bin/env python3
"""
Experimental Classification Training with Multiple Approaches
=============================================================

Based on analysis in CLASSIFICATION_IMPROVEMENT_PLAN.md

Usage:
    python experimental_training.py --experiment focal
    python experimental_training.py --experiment temperature
    python experimental_training.py --experiment mixup
    
Options:
    --experiment: {focal, temperature, mixup, contrastive}
    --dataset: Path to classification dataset
    --output: Output directory
    --epochs: Number of epochs (default: 40)
    --batch-size: Batch size (default: 32)
"""

import argparse
import sys
import shutil
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from keras import ops
from datetime import datetime


def focal_loss(alpha=0.25, gamma=2.0):
    """
    Focal Loss for addressing class imbalance and hard examples.
    
    FL(pt) = -alpha * (1-pt)^gamma * log(pt)
    
    Args:
        alpha: Weighting factor (0.25 works well)
        gamma: Focusing parameter (2.0 standard)
    """
    def loss(y_true, y_pred):
        # Clip predictions to prevent log(0)
        epsilon = 1e-7
        y_pred = ops.clip(y_pred, epsilon, 1.0 - epsilon)
        
        # Calculate cross entropy
        cross_entropy = -y_true * ops.log(y_pred)
        
        # Calculate focal weight: (1 - pt)^gamma
        pt = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        focal_weight = ops.power(1.0 - pt, gamma)
        
        # Apply focal weight and alpha
        focal_cross_entropy = alpha * focal_weight * cross_entropy
        
        return ops.sum(focal_cross_entropy, axis=-1)
    
    return loss


def create_focal_model(
    img_size=(224, 224),
    num_classes=9,
    dropout_rate=0.2,
    l2_reg=0.005
):
    """
    Create model with REDUCED regularization for focal loss.
    
    Changes from original:
    - Dropout: 0.4 → 0.2
    - L2: 0.01 → 0.005
    - Removed middle dropout layer
    """
    # Base model
    base_model = keras.applications.EfficientNetV2B0(
        include_top=False,
        weights='imagenet',
        input_shape=(*img_size, 3)
    )
    base_model.trainable = False
    
    # Custom head with LESS regularization
    inputs = keras.Input(shape=(*img_size, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)  # 0.4 → 0.2
    x = layers.Dense(512, activation='relu', kernel_regularizer=keras.regularizers.l2(l2_reg))(x)  # 0.01 → 0.005
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)  # 0.4 → 0.2
    x = layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(l2_reg))(x)
    # REMOVED: Dropout(0.3) layer
    
    # Output WITHOUT label smoothing (focal loss handles it)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    
    return model, base_model


def mixup_generator(generator, alpha=0.2):
    """
    Generate mixup augmented batches.
    
    Args:
        generator: Keras ImageDataGenerator
        alpha: Mixup beta distribution parameter
    """
    while True:
        # Get batch
        X, y = next(generator)
        
        # Sample mixing coefficient
        batch_size = len(X)
        lam = np.random.beta(alpha, alpha, size=batch_size)
        
        # Shuffle indices for pairing
        indices = np.random.permutation(batch_size)
        
        # Mix images
        X_mixed = np.zeros_like(X)
        y_mixed = np.zeros_like(y)
        
        for i in range(batch_size):
            lam_i = lam[i]
            X_mixed[i] = lam_i * X[i] + (1 - lam_i) * X[indices[i]]
            y_mixed[i] = lam_i * y[i] + (1 - lam_i) * y[indices[i]]
        
        yield X_mixed, y_mixed


def train_experiment_light_reg(
    dataset_path: Path,
    output_dir: Path,
    epochs=40,
    fine_tune_epochs=20,
    batch_size=32,
    img_size=(224, 224)
):
    """
    EXPERIMENT 4: Light Regularization Only
    
    Key changes:
    - Keep categorical crossentropy (original loss)
    - Label smoothing: 0.1 → 0.03 (light)
    - Dropout: [0.4, 0.4, 0.3] → [0.2, 0.2, 0.0]
    - L2: 0.01 → 0.005
    - Same augmentation as original
    """
    print("\n" + "="*80)
    print("EXPERIMENT 4: Light Regularization (No Focal Loss)")
    print("="*80)
    
    log_file = output_dir / 'training.log'
    
    def log(msg):
        print(msg)
        with open(log_file, 'a') as f:
            f.write(msg + '\n')
    
    log(f"Start time: {datetime.now()}")
    log(f"Dataset: {dataset_path}")
    log(f"Output: {output_dir}")
    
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
    
    # Data generators - SAME augmentation as original
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet_v2.preprocess_input,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.3,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],
        channel_shift_range=30,
        fill_mode='reflect'
    )
    
    val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet_v2.preprocess_input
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
    
    # Create model with LIGHT regularization
    log("\nCreating model with LIGHT regularization...")
    model, base_model = create_focal_model(
        img_size=img_size,
        num_classes=num_classes,
        dropout_rate=0.2,
        l2_reg=0.005
    )
    
    # Compile with standard loss but LIGHT label smoothing
    log("Using Categorical Crossentropy with LIGHT label smoothing (0.03)...")
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.00005),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.03),  # 0.1 → 0.03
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
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=7,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.TensorBoard(log_dir=str(output_dir / 'logs'))
    ]
    
    # Phase 1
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
    
    # Phase 2
    log(f"\n{'='*80}")
    log(f"PHASE 2: Fine-tuning ({fine_tune_epochs} epochs)")
    log(f"{'='*80}")
    
    base_model.trainable = True
    fine_tune_at = len(base_model.layers) - 30
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-5, weight_decay=0.00005),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.03),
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
        'experiment': 'light_regularization',
        'dropout': [0.2, 0.2, 0.0],
        'l2_reg': 0.005,
        'label_smoothing': 0.03,
        'val_accuracy': float(val_acc),
        'val_loss': float(val_loss)
    }
    
    import json
    with open(output_dir / 'model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    log(f"\nTraining complete! End time: {datetime.now()}")
    
    return model, history1, history2


def train_experiment_mixup(
    dataset_path: Path,
    output_dir: Path,
    epochs=40,
    fine_tune_epochs=20,
    batch_size=32,
    img_size=(224, 224),
    mixup_alpha=0.2
):
    """
    EXPERIMENT 3: Mixup + Reduced Regularization
    
    Key changes:
    - Mixup data augmentation (alpha=0.2)
    - NO label smoothing (mixup provides similar effect)
    - Reduced dropout: [0.4, 0.4, 0.3] → [0.2, 0.0, 0.0]
    - Normal categorical crossentropy
    """
    print("\n" + "="*80)
    print("EXPERIMENT 3: Mixup + Reduced Regularization")
    print("="*80)
    
    log_file = output_dir / 'training.log'
    
    def log(msg):
        print(msg)
        with open(log_file, 'a') as f:
            f.write(msg + '\n')
    
    log(f"Start time: {datetime.now()}")
    log(f"Dataset: {dataset_path}")
    log(f"Output: {output_dir}")
    log(f"Mixup alpha: {mixup_alpha}")
    
    # Prepare dataset (same as focal)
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
    
    # Data generators - LIGHT augmentation (mixup will handle more)
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet_v2.preprocess_input,
        # Reduced spatial augmentation
        rotation_range=15,  # 30 → 15
        width_shift_range=0.1,  # 0.2 → 0.1
        height_shift_range=0.1,
        zoom_range=0.15,  # 0.3 → 0.15
        horizontal_flip=True,
        fill_mode='reflect'
    )
    
    val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet_v2.preprocess_input
    )
    
    train_gen_base = train_datagen.flow_from_directory(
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
    
    # Wrap with Mixup
    log("Creating Mixup generator...")
    train_gen = mixup_generator(train_gen_base, alpha=mixup_alpha)
    
    # Create model with MINIMAL regularization
    log("\nCreating model with MINIMAL regularization...")
    
    base_model = keras.applications.EfficientNetV2B0(
        include_top=False,
        weights='imagenet',
        input_shape=(*img_size, 3)
    )
    base_model.trainable = False
    
    inputs = keras.Input(shape=(*img_size, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)  # Only light dropout at start
    x = layers.Dense(512, activation='relu', kernel_regularizer=keras.regularizers.l2(0.005))(x)
    x = layers.BatchNormalization()(x)
    # NO dropout here
    x = layers.Dense(256, activation='relu')(x)  # NO L2 reg
    # NO dropout here
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    
    # Compile - NO label smoothing (mixup handles it)
    log("Using Categorical Crossentropy (NO label smoothing - Mixup handles it)...")
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.00005),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.0),  # NO smoothing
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
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=7,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.TensorBoard(log_dir=str(output_dir / 'logs'))
    ]
    
    # Phase 1: Train top layers with Mixup
    log(f"\n{'='*80}")
    log(f"PHASE 1: Training with Mixup ({epochs} epochs)")
    log(f"{'='*80}")
    
    history1 = model.fit(
        train_gen,
        steps_per_epoch=len(train_gen_base),
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1  # Don't use class_weights with mixup
    )
    
    # Phase 2: Fine-tune
    log(f"\n{'='*80}")
    log(f"PHASE 2: Fine-tuning with Mixup ({fine_tune_epochs} epochs)")
    log(f"{'='*80}")
    
    base_model.trainable = True
    fine_tune_at = len(base_model.layers) - 30
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    
    log(f"Unfreezing {len(base_model.layers) - fine_tune_at} layers")
    
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-5, weight_decay=0.00005),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.0),
        metrics=['accuracy']
    )
    
    history2 = model.fit(
        train_gen,
        steps_per_epoch=len(train_gen_base),
        epochs=epochs + fine_tune_epochs,
        initial_epoch=len(history1.history['loss']),
        validation_data=val_gen,
        callbacks=callbacks,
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
        'experiment': 'mixup',
        'mixup_alpha': mixup_alpha,
        'dropout': [0.2, 0.0, 0.0],
        'l2_reg': 0.005,
        'label_smoothing': 0.0,
        'val_accuracy': float(val_acc),
        'val_loss': float(val_loss)
    }
    
    import json
    with open(output_dir / 'model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    log(f"\nTraining complete! End time: {datetime.now()}")
    
    return model, history1, history2


def train_experiment_focal(
    dataset_path: Path,
    output_dir: Path,
    epochs=40,
    fine_tune_epochs=20,
    batch_size=32,
    img_size=(224, 224)
):
    """
    EXPERIMENT 1: Focal Loss + Reduced Regularization
    
    Key changes:
    - Focal loss (alpha=0.25, gamma=2.0)
    - Label smoothing: 0.1 → 0.02
    - Dropout: [0.4, 0.4, 0.3] → [0.2, 0.2, removed]
    - L2: 0.01 → 0.005
    """
    print("\n" + "="*80)
    print("EXPERIMENT 1: Focal Loss + Reduced Regularization")
    print("="*80)
    
    log_file = output_dir / 'training.log'
    
    def log(msg):
        print(msg)
        with open(log_file, 'a') as f:
            f.write(msg + '\n')
    
    log(f"Start time: {datetime.now()}")
    log(f"Dataset: {dataset_path}")
    log(f"Output: {output_dir}")
    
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
        
        # Get images
        images = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.jpeg')) + list(class_dir.glob('*.png'))
        
        if len(images) == 0:
            log(f"Warning: {class_name} has no images!")
            continue
        
        # 80/20 split
        np.random.seed(42)
        np.random.shuffle(images)
        split_idx = int(len(images) * 0.8)
        train_images = images[:split_idx]
        val_images = images[split_idx:]
        
        # Create class dirs
        (train_dir / class_name).mkdir(exist_ok=True)
        (val_dir / class_name).mkdir(exist_ok=True)
        
        # Copy images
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
    
    # Data generators - SAME augmentation as original
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet_v2.preprocess_input,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.3,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],
        channel_shift_range=30,
        fill_mode='reflect'
    )
    
    val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet_v2.preprocess_input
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
    log("\nCreating model with REDUCED regularization...")
    model, base_model = create_focal_model(
        img_size=img_size,
        num_classes=num_classes,
        dropout_rate=0.2,  # Was 0.4
        l2_reg=0.005       # Was 0.01
    )
    
    # Compile with FOCAL LOSS
    log("Using Focal Loss (alpha=0.25, gamma=2.0)...")
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.00005),  # Reduced weight_decay
        loss=focal_loss(alpha=0.25, gamma=2.0),  # FOCAL LOSS instead of CategoricalCrossentropy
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
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=7,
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
    fine_tune_at = len(base_model.layers) - 30
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    
    log(f"Unfreezing {len(base_model.layers) - fine_tune_at} layers")
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-5, weight_decay=0.00005),
        loss=focal_loss(alpha=0.25, gamma=2.0),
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
    
    # Save class names
    with open(output_dir / 'class_names.txt', 'w') as f:
        for name in class_names:
            f.write(f"{name}\n")
    
    log(f"\nClass names saved to: {output_dir / 'class_names.txt'}")
    
    # Export to TFLite
    log("\nExporting to TFLite...")
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    tflite_path = output_dir / 'model.tflite'
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    log(f"  Standard TFLite: {tflite_path} ({len(tflite_model)/1024/1024:.2f} MB)")
    
    # FP16 quantized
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
        'experiment': 'focal_loss',
        'focal_alpha': 0.25,
        'focal_gamma': 2.0,
        'dropout': 0.2,
        'l2_reg': 0.005,
        'label_smoothing': 0.0,
        'val_accuracy': float(val_acc),
        'val_loss': float(val_loss)
    }
    
    import json
    with open(output_dir / 'model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    log(f"\nMetadata saved to: {output_dir / 'model_metadata.json'}")
    log(f"\nTraining complete! End time: {datetime.now()}")
    
    return model, history1, history2


def main():
    parser = argparse.ArgumentParser(description='Experimental Classification Training')
    parser.add_argument('--experiment', type=str, default='focal',
                        choices=['focal', 'mixup', 'light', 'temperature', 'contrastive'],
                        help='Experiment type')
    parser.add_argument('--dataset', type=str, 
                        default='/mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW',
                        help='Path to classification dataset')
    parser.add_argument('--output', type=str,
                        default='training_outputs/classification_focal',
                        help='Output directory')
    parser.add_argument('--epochs', type=int, default=40,
                        help='Number of epochs for phase 1')
    parser.add_argument('--fine-tune-epochs', type=int, default=20,
                        help='Number of fine-tuning epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--img-size', type=int, default=224,
                        help='Image size (will be size x size)')
    
    args = parser.parse_args()
    
    # Validate dataset
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"❌ Dataset not found: {dataset_path}")
        sys.exit(1)
    
    # Create output dir
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n🚀 Starting Experimental Training")
    print(f"   Experiment: {args.experiment}")
    print(f"   Dataset: {dataset_path}")
    print(f"   Output: {output_dir}")
    
    # Run experiment
    if args.experiment == 'focal':
        model, hist1, hist2 = train_experiment_focal(
            dataset_path=dataset_path,
            output_dir=output_dir,
            epochs=args.epochs,
            fine_tune_epochs=args.fine_tune_epochs,
            batch_size=args.batch_size,
            img_size=(args.img_size, args.img_size)
        )
        
        print("\n✅ Focal Loss experiment complete!")
        print(f"\nNext steps:")
        print(f"1. Copy {output_dir}/model.tflite to api/models/classification/")
        print(f"2. Copy {output_dir}/model_metadata.json to api/models/classification/")
        print(f"3. Run: cd api && python test_real_image.py")
        print(f"4. Check variance - should be > 0.5% (was < 0.02%)")
    
    elif args.experiment == 'mixup':
        model, hist1, hist2 = train_experiment_mixup(
            dataset_path=dataset_path,
            output_dir=output_dir,
            epochs=args.epochs,
            fine_tune_epochs=args.fine_tune_epochs,
            batch_size=args.batch_size,
            img_size=(args.img_size, args.img_size)
        )
        
        print("\n✅ Mixup experiment complete!")
    
    elif args.experiment == 'light':
        model, hist1, hist2 = train_experiment_light_reg(
            dataset_path=dataset_path,
            output_dir=output_dir,
            epochs=args.epochs,
            fine_tune_epochs=args.fine_tune_epochs,
            batch_size=args.batch_size,
            img_size=(args.img_size, args.img_size)
        )
        
        print("\n✅ Light Regularization experiment complete!")
        
    elif args.experiment == 'temperature':
        print("⚠️  Temperature scaling not yet implemented")
        print("   Will be added as post-processing calibration")
        
    elif args.experiment == 'contrastive':
        print("⚠️  Contrastive learning not yet implemented")
    
    else:
        print(f"❌ Unknown experiment: {args.experiment}")


if __name__ == '__main__':
    main()
