#!/usr/bin/env python3
"""
Advanced Training Pipeline for Acne Classification
====================================================
Target: Mobile app (Acnoryx) - 128x128 TFLite with Caffe preprocessing
Base: ResNet50 (best at 87.1%) with progressive unfreezing + advanced augmentations

Key improvements over previous training:
1. Match mobile app preprocessing exactly (Caffe: RGB mean subtraction)
2. Progressive unfreezing (3 phases) for better feature learning
3. Mixup + CutMix augmentation for small dataset
4. Multi-scale training (simulate zoomed/tiny crops)
5. Knowledge distillation ready
6. Proper TFLite export with quantization options
"""

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, backend as K


# ============================================================================
# DATA AUGMENTATION
# ============================================================================

class AdvancedAugmentation:
    """Advanced augmentation pipeline for small acne crops."""

    def __init__(self, img_size=128, mixup_alpha=0.3, cutmix_alpha=1.0):
        self.img_size = img_size
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha

    def mixup(self, images, labels):
        """Mixup: blend two images and labels."""
        batch_size = tf.shape(images)[0]
        lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
        lam = max(lam, 1 - lam)  # Ensure dominant image is clear
        indices = tf.random.shuffle(tf.range(batch_size))
        mixed_images = lam * images + (1 - lam) * tf.gather(images, indices)
        mixed_labels = lam * labels + (1 - lam) * tf.gather(labels, indices)
        return mixed_images, mixed_labels

    def cutmix(self, images, labels):
        """CutMix: cut and paste rectangular regions between images."""
        batch_size = tf.shape(images)[0]
        lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)

        # Random box
        cut_ratio = np.sqrt(1.0 - lam)
        cut_w = int(self.img_size * cut_ratio)
        cut_h = int(self.img_size * cut_ratio)
        cx = np.random.randint(self.img_size)
        cy = np.random.randint(self.img_size)
        x1 = np.clip(cx - cut_w // 2, 0, self.img_size)
        y1 = np.clip(cy - cut_h // 2, 0, self.img_size)
        x2 = np.clip(cx + cut_w // 2, 0, self.img_size)
        y2 = np.clip(cy + cut_h // 2, 0, self.img_size)

        indices = tf.random.shuffle(tf.range(batch_size))
        shuffled = tf.gather(images, indices)

        # Create mask
        mask = np.ones((self.img_size, self.img_size, 1), dtype=np.float32)
        mask[y1:y2, x1:x2, :] = 0
        mask = tf.constant(mask)

        mixed = images * mask + shuffled * (1 - mask)
        # Adjust lambda based on actual cut area
        actual_lam = 1 - (x2 - x1) * (y2 - y1) / (self.img_size * self.img_size)
        mixed_labels = actual_lam * labels + (1 - actual_lam) * tf.gather(labels, indices)
        return mixed, mixed_labels

    def random_erasing(self, image, prob=0.3):
        """Random erasing for regularization."""
        if np.random.random() > prob:
            return image
        h, w = self.img_size, self.img_size
        area = h * w
        target_area = np.random.uniform(0.02, 0.2) * area
        aspect = np.random.uniform(0.3, 3.3)
        eh = int(np.sqrt(target_area * aspect))
        ew = int(np.sqrt(target_area / aspect))
        if eh < h and ew < w:
            x1 = np.random.randint(0, w - ew)
            y1 = np.random.randint(0, h - eh)
            image = image.numpy() if hasattr(image, 'numpy') else image
            image[y1:y1+eh, x1:x1+ew, :] = np.random.uniform(0, 255, (eh, ew, 3)).astype(np.float32)
        return image


class MultiScaleGenerator(keras.utils.Sequence):
    """Generate multi-scale crops to simulate zoom-in and zoom-out scenarios."""

    def __init__(self, base_generator, img_size=128, num_classes=9,
                 augmentor=None, multi_scale_prob=0.3):
        self.base_gen = base_generator
        self.img_size = img_size
        self.num_classes = num_classes
        self.aug = augmentor
        self.multi_scale_prob = multi_scale_prob
        self.samples = base_generator.samples
        self.batch_size = base_generator.batch_size

    def __len__(self):
        return len(self.base_gen)

    def __getitem__(self, idx):
        images, labels = self.base_gen[idx]

        # Multi-scale: randomly resize then crop back to simulate different zoom levels
        if np.random.random() < self.multi_scale_prob:
            scale = np.random.uniform(0.7, 1.4)
            new_size = int(self.img_size * scale)
            new_size = max(new_size, 32)  # Minimum size

            resized = tf.image.resize(images, [new_size, new_size])
            if new_size > self.img_size:
                # Random crop
                images = tf.image.random_crop(
                    resized, [tf.shape(images)[0], self.img_size, self.img_size, 3]
                )
            else:
                # Pad and crop
                images = tf.image.resize_with_crop_or_pad(resized, self.img_size, self.img_size)

        # Apply mixup or cutmix (50% chance each when triggered)
        if self.aug and np.random.random() < 0.5:
            if np.random.random() < 0.5:
                images, labels = self.aug.mixup(images, labels)
            else:
                images, labels = self.aug.cutmix(images, labels)

        return images, labels

    def on_epoch_end(self):
        self.base_gen.on_epoch_end()


# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

def create_resnet50_model(img_size=128, num_classes=9, dropout=0.3):
    """
    ResNet50 optimized for 128x128 acne classification.
    Uses Caffe preprocessing (matching mobile app exactly).
    """
    base_model = keras.applications.ResNet50(
        include_top=False,
        weights='imagenet',
        input_shape=(img_size, img_size, 3)
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = base_model(inputs, training=False)

    # Multi-scale feature extraction
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)

    # Deeper head for better discrimination
    x = layers.Dense(512, kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(dropout * 0.7)(x)

    x = layers.Dense(256, kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(dropout * 0.5)(x)

    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return keras.Model(inputs, outputs), base_model


def create_efficientnet_model(img_size=128, num_classes=9, dropout=0.3):
    """EfficientNetV2B0 alternative for comparison."""
    base_model = keras.applications.EfficientNetV2B0(
        include_top=False,
        weights='imagenet',
        input_shape=(img_size, img_size, 3)
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout * 0.7)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return keras.Model(inputs, outputs), base_model


# ============================================================================
# LOSS FUNCTIONS
# ============================================================================

def focal_loss(alpha=0.25, gamma=2.0):
    """Focal Loss for handling class imbalance."""
    def loss(y_true, y_pred):
        epsilon = 1e-7
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        cross_entropy = -y_true * tf.math.log(y_pred)
        pt = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        focal_weight = tf.pow(1.0 - pt, gamma)
        return tf.reduce_sum(alpha * focal_weight * cross_entropy, axis=-1)
    return loss


def label_smoothing_focal_loss(alpha=0.25, gamma=2.0, smoothing=0.05):
    """Focal Loss with label smoothing for better calibration."""
    def loss(y_true, y_pred):
        num_classes = tf.cast(tf.shape(y_true)[-1], tf.float32)
        y_true_smooth = y_true * (1 - smoothing) + smoothing / num_classes
        epsilon = 1e-7
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        cross_entropy = -y_true_smooth * tf.math.log(y_pred)
        pt = y_true_smooth * y_pred + (1 - y_true_smooth) * (1 - y_pred)
        focal_weight = tf.pow(1.0 - pt, gamma)
        return tf.reduce_sum(alpha * focal_weight * cross_entropy, axis=-1)
    return loss


# ============================================================================
# TRAINING PIPELINE
# ============================================================================

def prepare_dataset(dataset_path, output_dir, val_split=0.2, seed=42):
    """Prepare train/val split with stratified sampling."""
    train_dir = output_dir / 'prepared_dataset' / 'train'
    val_dir = output_dir / 'prepared_dataset' / 'val'

    # Check if already prepared
    if train_dir.exists() and val_dir.exists():
        existing_classes = [d.name for d in sorted(train_dir.iterdir()) if d.is_dir()]
        if len(existing_classes) > 0:
            print(f"  Using existing prepared dataset ({len(existing_classes)} classes)")
            return train_dir, val_dir, existing_classes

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
        if not images:
            continue

        np.random.seed(seed)
        np.random.shuffle(images)
        split_idx = int(len(images) * (1 - val_split))
        train_images = images[:split_idx]
        val_images = images[split_idx:]

        (train_dir / class_name).mkdir(exist_ok=True)
        (val_dir / class_name).mkdir(exist_ok=True)

        for img in train_images:
            dst = train_dir / class_name / img.name
            if not dst.exists():
                shutil.copy2(img, dst)
        for img in val_images:
            dst = val_dir / class_name / img.name
            if not dst.exists():
                shutil.copy2(img, dst)

        class_counts[class_name] = {'train': len(train_images), 'val': len(val_images)}
        print(f"  {class_name}: {len(train_images)} train, {len(val_images)} val")

    return train_dir, val_dir, class_names


def compute_class_weights(train_dir, class_names):
    """Compute balanced class weights."""
    counts = []
    for name in class_names:
        class_dir = train_dir / name
        n = len(list(class_dir.iterdir()))
        counts.append(n)

    total = sum(counts)
    n_classes = len(counts)
    weights = {i: total / (n_classes * c) for i, c in enumerate(counts)}
    return weights


def train_classification(
    dataset_path: Path,
    output_dir: Path,
    architecture: str = 'resnet50',
    img_size: int = 128,
    batch_size: int = 32,
    phase1_epochs: int = 40,
    phase2_epochs: int = 30,
    phase3_epochs: int = 20,
    use_mixup: bool = True,
    use_focal: bool = True,
    label_smoothing: float = 0.05,
):
    """
    3-phase progressive training pipeline.

    Phase 1: Frozen backbone, train head only (high LR)
    Phase 2: Unfreeze top 30% of backbone (medium LR)
    Phase 3: Unfreeze all, fine-tune everything (low LR)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / 'training.log'

    def log(msg):
        print(msg)
        with open(log_file, 'a') as f:
            f.write(msg + '\n')

    log(f"\n{'='*80}")
    log(f"ADVANCED ACNE CLASSIFICATION TRAINING")
    log(f"{'='*80}")
    log(f"Time: {datetime.now()}")
    log(f"Architecture: {architecture}")
    log(f"Input: {img_size}x{img_size}")
    log(f"Mixup/CutMix: {use_mixup}")
    log(f"Loss: {'Focal + LS' if use_focal else 'CCE + LS'}")
    log(f"Phases: {phase1_epochs} + {phase2_epochs} + {phase3_epochs} epochs")

    # Prepare dataset
    log("\n--- Preparing dataset ---")
    train_dir, val_dir, class_names = prepare_dataset(dataset_path, output_dir)
    num_classes = len(class_names)
    log(f"Classes ({num_classes}): {class_names}")

    class_weights = compute_class_weights(train_dir, class_names)
    log(f"Class weights: {class_weights}")

    # Preprocessing function matching mobile app (Caffe: RGB mean subtraction)
    if architecture == 'resnet50':
        preprocess_fn = keras.applications.resnet50.preprocess_input
        log("Preprocessing: Caffe mode (RGB mean subtraction: 103.939, 116.779, 123.68)")
    elif architecture == 'efficientnet':
        preprocess_fn = keras.applications.efficientnet_v2.preprocess_input
        log("Preprocessing: EfficientNet mode ([-1, 1] scaling)")
    else:
        preprocess_fn = keras.applications.resnet50.preprocess_input
        log("Preprocessing: Caffe mode (default)")

    # Data generators
    train_datagen = keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=preprocess_fn,
        rotation_range=25,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.25,
        horizontal_flip=True,
        vertical_flip=False,
        brightness_range=[0.7, 1.3],
        shear_range=10,
        channel_shift_range=20,
        fill_mode='reflect',
    )

    val_datagen = keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=preprocess_fn
    )

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True,
        interpolation='bicubic',
    )

    val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False,
        interpolation='bicubic',
    )

    # Wrap with advanced augmentation
    if use_mixup:
        augmentor = AdvancedAugmentation(img_size=img_size, mixup_alpha=0.3, cutmix_alpha=1.0)
        train_gen = MultiScaleGenerator(
            train_gen, img_size=img_size, num_classes=num_classes,
            augmentor=augmentor, multi_scale_prob=0.3
        )
        log("Advanced augmentation enabled: Mixup + CutMix + MultiScale")

    # Create model
    log(f"\n--- Creating {architecture} model ---")
    if architecture == 'resnet50':
        model, base_model = create_resnet50_model(img_size, num_classes, dropout=0.3)
    elif architecture == 'efficientnet':
        model, base_model = create_efficientnet_model(img_size, num_classes, dropout=0.3)
    else:
        model, base_model = create_resnet50_model(img_size, num_classes, dropout=0.3)

    # Loss function
    if use_focal:
        loss_fn = label_smoothing_focal_loss(alpha=0.25, gamma=2.0, smoothing=label_smoothing)
        log(f"Loss: Focal Loss (alpha=0.25, gamma=2.0, smoothing={label_smoothing})")
    else:
        loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
        log(f"Loss: CCE (smoothing={label_smoothing})")

    best_model_path = str(output_dir / 'best_model.keras')
    phase_best_path = str(output_dir / 'phase_best.keras')
    overall_best_acc = 0.0

    # Shared callbacks
    def get_callbacks(phase_name):
        cbs = [
            keras.callbacks.ModelCheckpoint(
                phase_best_path,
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
            keras.callbacks.TensorBoard(
                log_dir=str(output_dir / 'logs' / phase_name)
            ),
        ]
        if phase_name != 'phase3':
            cbs.append(keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=7,
                min_lr=1e-7,
                verbose=1
            ))
        return cbs

    def save_if_best(phase_acc, phase_name):
        nonlocal overall_best_acc
        if phase_acc > overall_best_acc:
            overall_best_acc = phase_acc
            shutil.copy2(phase_best_path, best_model_path)
            log(f"  >>> New overall best: {phase_acc*100:.2f}% (from {phase_name})")
        else:
            log(f"  {phase_name} best {phase_acc*100:.2f}% <= overall {overall_best_acc*100:.2f}%")

    total_epochs = 0
    best_val_acc = 0

    # ==== PHASE 1: Train head only ====
    log(f"\n{'='*80}")
    log(f"PHASE 1: Training head ({phase1_epochs} epochs, LR=1e-3)")
    log(f"{'='*80}")

    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
        loss=loss_fn,
        metrics=['accuracy']
    )
    model.summary(print_fn=lambda x: None)  # Suppress verbose summary
    trainable_count = sum(1 for l in model.layers if l.trainable)
    log(f"Trainable layers: {trainable_count}")

    h1 = model.fit(
        train_gen,
        epochs=phase1_epochs,
        validation_data=val_gen,
        callbacks=get_callbacks('phase1'),
        class_weight=class_weights,
        verbose=1
    )
    total_epochs += len(h1.history['loss'])
    p1_acc = max(h1.history['val_accuracy'])
    log(f"Phase 1 best val_accuracy: {p1_acc*100:.2f}%")
    best_val_acc = max(best_val_acc, p1_acc)
    save_if_best(p1_acc, 'phase1')

    # ==== PHASE 2: Unfreeze top 30% of backbone ====
    log(f"\n{'='*80}")
    log(f"PHASE 2: Fine-tune top 30% ({phase2_epochs} epochs, LR=3e-5)")
    log(f"{'='*80}")

    base_model.trainable = True
    n_layers = len(base_model.layers)
    freeze_until = int(n_layers * 0.7)
    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False

    trainable_base = sum(1 for l in base_model.layers if l.trainable)
    log(f"Base model: {trainable_base}/{n_layers} layers trainable (top 30%)")

    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=3e-5, weight_decay=1e-4),
        loss=loss_fn,
        metrics=['accuracy']
    )

    h2 = model.fit(
        train_gen,
        epochs=total_epochs + phase2_epochs,
        initial_epoch=total_epochs,
        validation_data=val_gen,
        callbacks=get_callbacks('phase2'),
        class_weight=class_weights,
        verbose=1
    )
    total_epochs += len(h2.history['loss'])
    p2_acc = max(h2.history['val_accuracy'])
    log(f"Phase 2 best val_accuracy: {p2_acc*100:.2f}%")
    best_val_acc = max(best_val_acc, p2_acc)
    save_if_best(p2_acc, 'phase2')

    # ==== PHASE 3: Full fine-tune ====
    log(f"\n{'='*80}")
    log(f"PHASE 3: Full fine-tune ({phase3_epochs} epochs, LR=1e-5)")
    log(f"{'='*80}")

    for layer in base_model.layers:
        layer.trainable = True

    # Use cosine decay for final phase
    steps_per_epoch_est = max(1, len(train_gen))
    cosine_decay = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-5,
        decay_steps=phase3_epochs * steps_per_epoch_est,
        alpha=1e-7
    )

    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=cosine_decay, weight_decay=1e-4),
        loss=loss_fn,
        metrics=['accuracy']
    )
    trainable_all = sum(1 for l in model.layers if l.trainable)
    log(f"All layers trainable: {trainable_all}")

    h3 = model.fit(
        train_gen,
        epochs=total_epochs + phase3_epochs,
        initial_epoch=total_epochs,
        validation_data=val_gen,
        callbacks=get_callbacks('phase3'),
        class_weight=class_weights,
        verbose=1
    )
    p3_acc = max(h3.history['val_accuracy'])
    log(f"Phase 3 best val_accuracy: {p3_acc*100:.2f}%")
    best_val_acc = max(best_val_acc, p3_acc)
    save_if_best(p3_acc, 'phase3')

    # ==== Final Evaluation ====
    log(f"\n{'='*80}")
    log(f"FINAL EVALUATION")
    log(f"{'='*80}")

    # Load best model
    model = keras.models.load_model(best_model_path, compile=False)
    model.compile(loss=loss_fn, metrics=['accuracy'])

    val_loss, val_acc = model.evaluate(val_gen, verbose=1)
    log(f"Best model - Val Accuracy: {val_acc*100:.2f}%, Val Loss: {val_loss:.4f}")

    # Per-class accuracy
    log("\nPer-class evaluation:")
    val_gen_eval = val_datagen.flow_from_directory(
        val_dir,
        target_size=(img_size, img_size),
        batch_size=1,
        class_mode='categorical',
        shuffle=False,
        interpolation='bicubic',
    )
    predictions = model.predict(val_gen_eval, verbose=0)
    pred_classes = np.argmax(predictions, axis=1)
    true_classes = val_gen_eval.classes

    from collections import Counter
    correct_per_class = Counter()
    total_per_class = Counter()
    for pred, true in zip(pred_classes, true_classes):
        total_per_class[true] += 1
        if pred == true:
            correct_per_class[true] += 1

    for i, name in enumerate(class_names):
        total = total_per_class.get(i, 0)
        correct = correct_per_class.get(i, 0)
        acc = correct / total * 100 if total > 0 else 0
        log(f"  {name}: {correct}/{total} = {acc:.1f}%")

    # Confusion matrix summary
    log("\nConfusion matrix (predicted vs true):")
    from sklearn.metrics import classification_report, confusion_matrix
    try:
        report = classification_report(true_classes, pred_classes,
                                        target_names=class_names, digits=3)
        log(report)
    except ImportError:
        log("  (sklearn not available for detailed report)")

    # Save class names
    with open(output_dir / 'class_names.txt', 'w') as f:
        for name in class_names:
            f.write(f"{name}\n")

    # ==== Export to TFLite ====
    log("\n--- Exporting to TFLite ---")
    export_tflite(model, output_dir, img_size)

    # Save metadata
    metadata = {
        'class_names': class_names,
        'class_labels': {name: name for name in class_names},
        'num_classes': num_classes,
        'image_size': [img_size, img_size],
        'experiment': f'advanced_{architecture}_{img_size}',
        'architecture': architecture,
        'preprocessing': 'caffe' if architecture == 'resnet50' else 'tf',
        'preprocessing_detail': {
            'mode': 'caffe',
            'mean_rgb': [103.939, 116.779, 123.68],
            'scale': 'none (0-255 range, subtract mean)',
        } if architecture == 'resnet50' else {
            'mode': 'tf',
            'scale': '[-1, 1]'
        },
        'phases': f'{phase1_epochs}+{phase2_epochs}+{phase3_epochs}',
        'use_mixup_cutmix': use_mixup,
        'use_focal_loss': use_focal,
        'label_smoothing': label_smoothing,
        'val_accuracy': float(val_acc),
        'val_loss': float(val_loss),
        'best_val_accuracy': float(best_val_acc),
        'trained_at': str(datetime.now()),
    }
    with open(output_dir / 'model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    log(f"\nTraining complete! Best accuracy: {best_val_acc*100:.2f}%")
    log(f"Models saved to: {output_dir}")
    return model, best_val_acc


def export_tflite(model, output_dir, img_size):
    """Export model to TFLite with multiple quantization options."""

    # Standard float32
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
    ]
    tflite_model = converter.convert()
    path_f32 = output_dir / 'model.tflite'
    with open(path_f32, 'wb') as f:
        f.write(tflite_model)
    print(f"  Float32 TFLite: {path_f32} ({len(tflite_model)/1024/1024:.2f} MB)")

    # Float16 quantization (good balance of size and accuracy)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_fp16 = converter.convert()
    path_fp16 = output_dir / 'model_fp16.tflite'
    with open(path_fp16, 'wb') as f:
        f.write(tflite_fp16)
    print(f"  Float16 TFLite: {path_fp16} ({len(tflite_fp16)/1024/1024:.2f} MB)")

    # Dynamic range quantization (smallest size)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_int8 = converter.convert()
    path_int8 = output_dir / 'model_dynamic_quant.tflite'
    with open(path_int8, 'wb') as f:
        f.write(tflite_int8)
    print(f"  Dynamic Quant TFLite: {path_int8} ({len(tflite_int8)/1024/1024:.2f} MB)")

    # Verify TFLite model
    print("\n  Verifying TFLite output...")
    interpreter = tf.lite.Interpreter(model_path=str(path_f32))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print(f"  Input shape: {input_details[0]['shape']}, dtype: {input_details[0]['dtype']}")
    print(f"  Output shape: {output_details[0]['shape']}, dtype: {output_details[0]['dtype']}")

    # Run test inference
    test_input = np.random.rand(1, img_size, img_size, 3).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], test_input)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    print(f"  Test output sum: {output.sum():.4f} (should be ~1.0)")


# ============================================================================
# DETECTION TRAINING
# ============================================================================

def train_detection(
    data_yaml: str,
    output_dir: Path,
    base_model: str = 'yolov8m.pt',
    img_size: int = 896,
    epochs: int = 100,
    batch_size: int = 8,
):
    """
    Train YOLOv8 detection model optimized for small acne detection.
    Output: ONNX at 896x896 (matching mobile app).
    """
    from ultralytics import YOLO

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*80}")
    print(f"DETECTION TRAINING - YOLOv8m @ {img_size}x{img_size}")
    print(f"{'='*80}")

    model = YOLO(base_model)

    # Stage 1: Standard training at 640
    print("\n--- Stage 1: 640x640, {epochs//2} epochs ---")
    results1 = model.train(
        data=data_yaml,
        epochs=max(epochs // 2, 50),
        imgsz=640,
        batch=batch_size * 2,  # Larger batch at lower res
        lr0=0.01,
        lrf=0.01,
        optimizer='AdamW',
        weight_decay=0.0005,
        warmup_epochs=5,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        degrees=15,
        translate=0.2,
        scale=0.5,
        fliplr=0.5,
        erasing=0.1,
        amp=True,
        patience=30,
        project=str(output_dir),
        name='stage1',
        exist_ok=True,
        verbose=True,
    )

    # Find best weights from stage 1
    stage1_best = output_dir / 'stage1' / 'weights' / 'best.pt'
    if not stage1_best.exists():
        stage1_best = output_dir / 'stage1' / 'weights' / 'last.pt'

    # Stage 2: Fine-tune at high resolution for small objects
    print(f"\n--- Stage 2: {img_size}x{img_size}, {epochs//2} epochs ---")
    model2 = YOLO(str(stage1_best))
    results2 = model2.train(
        data=data_yaml,
        epochs=max(epochs // 2, 30),
        imgsz=img_size,
        batch=batch_size,
        lr0=0.001,
        lrf=0.001,
        optimizer='AdamW',
        weight_decay=0.0005,
        warmup_epochs=3,
        mosaic=0.3,        # Reduced for fine-tuning
        mixup=0.0,
        copy_paste=0.0,
        degrees=10,
        translate=0.1,
        scale=0.3,
        fliplr=0.5,
        erasing=0.0,
        amp=True,
        patience=20,
        project=str(output_dir),
        name='stage2',
        exist_ok=True,
        verbose=True,
    )

    # Export to ONNX
    stage2_best = output_dir / 'stage2' / 'weights' / 'best.pt'
    if not stage2_best.exists():
        stage2_best = output_dir / 'stage2' / 'weights' / 'last.pt'

    print(f"\n--- Exporting to ONNX ({img_size}x{img_size}) ---")
    export_model = YOLO(str(stage2_best))
    export_model.export(
        format='onnx',
        imgsz=img_size,
        simplify=True,
        opset=12,
        dynamic=False,
    )

    onnx_path = str(stage2_best).replace('.pt', '.onnx')
    final_onnx = output_dir / 'model.onnx'
    if os.path.exists(onnx_path):
        shutil.copy2(onnx_path, final_onnx)
        size_mb = os.path.getsize(final_onnx) / 1024 / 1024
        print(f"  ONNX model: {final_onnx} ({size_mb:.1f} MB)")

    # Validate
    print("\n--- Validating detection model ---")
    val_model = YOLO(str(stage2_best))
    metrics = val_model.val(data=data_yaml, imgsz=img_size, batch=batch_size)
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall: {metrics.box.mr:.4f}")

    return metrics


# ============================================================================
# COMPREHENSIVE TESTING
# ============================================================================

def test_classification_model(model_dir: Path, dataset_path: Path, img_size: int = 128):
    """Comprehensive testing of classification model."""
    print(f"\n{'='*80}")
    print(f"COMPREHENSIVE CLASSIFICATION TEST")
    print(f"{'='*80}")

    # Load metadata
    meta_path = model_dir / 'model_metadata.json'
    with open(meta_path) as f:
        meta = json.load(f)

    class_names = meta['class_names']
    preprocessing = meta.get('preprocessing', 'caffe')

    # Test TFLite model
    tflite_path = model_dir / 'model.tflite'
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print(f"Model: {tflite_path}")
    print(f"Input: {input_details[0]['shape']}")
    print(f"Classes: {len(class_names)}")

    # Preprocess function for inference
    if preprocessing == 'caffe':
        def preprocess(img):
            img = img.astype(np.float32)
            # Caffe preprocessing: subtract ImageNet mean (RGB order)
            img[..., 0] -= 103.939  # R
            img[..., 1] -= 116.779  # G
            img[..., 2] -= 123.68   # B
            return img
    else:
        def preprocess(img):
            return img.astype(np.float32) / 127.5 - 1.0

    # Test on validation set
    val_dir = model_dir / 'prepared_dataset' / 'val'
    if not val_dir.exists():
        print("No validation set found for testing")
        return

    correct = 0
    total = 0
    per_class_correct = {}
    per_class_total = {}
    confidences = []
    predictions_log = []

    for class_dir in sorted(val_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        class_name = class_dir.name
        class_idx = class_names.index(class_name) if class_name in class_names else -1
        per_class_correct[class_name] = 0
        per_class_total[class_name] = 0

        for img_path in class_dir.iterdir():
            try:
                img = keras.preprocessing.image.load_img(
                    img_path, target_size=(img_size, img_size)
                )
                img_array = keras.preprocessing.image.img_to_array(img)
                processed = preprocess(img_array)
                processed = np.expand_dims(processed, axis=0)

                interpreter.set_tensor(input_details[0]['index'], processed)
                interpreter.invoke()
                output = interpreter.get_tensor(output_details[0]['index'])[0]

                pred_idx = np.argmax(output)
                pred_conf = output[pred_idx]
                pred_name = class_names[pred_idx]

                total += 1
                per_class_total[class_name] += 1
                confidences.append(pred_conf)

                if pred_idx == class_idx:
                    correct += 1
                    per_class_correct[class_name] += 1
                else:
                    predictions_log.append(
                        f"  WRONG: {img_path.name} | True: {class_name} | Pred: {pred_name} ({pred_conf:.2%})"
                    )
            except Exception as e:
                print(f"  Error processing {img_path}: {e}")

    overall_acc = correct / total * 100 if total > 0 else 0
    avg_conf = np.mean(confidences) if confidences else 0

    print(f"\n--- Results ---")
    print(f"Overall Accuracy: {correct}/{total} = {overall_acc:.2f}%")
    print(f"Average Confidence: {avg_conf:.2%}")

    print(f"\nPer-class accuracy:")
    for name in class_names:
        t = per_class_total.get(name, 0)
        c = per_class_correct.get(name, 0)
        acc = c / t * 100 if t > 0 else 0
        bar = '█' * int(acc / 5) + '░' * (20 - int(acc / 5))
        print(f"  {name:<25s} {bar} {c}/{t} = {acc:.1f}%")

    # Test multi-scale robustness
    print(f"\n--- Multi-scale Robustness Test ---")
    scales = [0.5, 0.75, 1.0, 1.5, 2.0]
    for scale in scales:
        test_size = int(img_size * scale)
        correct_s = 0
        total_s = 0
        for class_dir in sorted(val_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            class_idx = class_names.index(class_name) if class_name in class_names else -1
            for img_path in list(class_dir.iterdir())[:3]:  # 3 per class for speed
                try:
                    img = keras.preprocessing.image.load_img(img_path, target_size=(test_size, test_size))
                    img = img.resize((img_size, img_size))  # Resize back
                    img_array = keras.preprocessing.image.img_to_array(img)
                    processed = preprocess(img_array)
                    processed = np.expand_dims(processed, axis=0)
                    interpreter.set_tensor(input_details[0]['index'], processed)
                    interpreter.invoke()
                    output = interpreter.get_tensor(output_details[0]['index'])[0]
                    if np.argmax(output) == class_idx:
                        correct_s += 1
                    total_s += 1
                except Exception:
                    pass
        acc_s = correct_s / total_s * 100 if total_s > 0 else 0
        print(f"  Scale {scale:.1f}x ({test_size}px): {correct_s}/{total_s} = {acc_s:.1f}%")

    # Test diversity (variance of predictions)
    print(f"\n--- Prediction Diversity Test ---")
    unique_preds = len(set(np.argmax(
        [interpreter.set_tensor(input_details[0]['index'],
         np.expand_dims(preprocess(keras.preprocessing.image.img_to_array(
             keras.preprocessing.image.load_img(
                 list(list(val_dir.iterdir())[0].iterdir())[0],
                 target_size=(img_size, img_size)
             )
         )), axis=0)) or interpreter.invoke() or interpreter.get_tensor(output_details[0]['index'])[0]
         for _ in range(1)  # Just use the first result
    ], axis=1) if len(list(val_dir.iterdir())) > 0 else []))

    # Proper diversity test
    all_preds = []
    for class_dir in sorted(val_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        for img_path in list(class_dir.iterdir())[:2]:
            try:
                img = keras.preprocessing.image.load_img(img_path, target_size=(img_size, img_size))
                img_array = keras.preprocessing.image.img_to_array(img)
                processed = preprocess(img_array)
                processed = np.expand_dims(processed, axis=0)
                interpreter.set_tensor(input_details[0]['index'], processed)
                interpreter.invoke()
                output = interpreter.get_tensor(output_details[0]['index'])[0]
                all_preds.append(np.argmax(output))
            except Exception:
                pass

    unique_classes = len(set(all_preds))
    print(f"  Unique predictions: {unique_classes}/{len(class_names)} classes")
    print(f"  Prediction distribution: {dict(zip(*np.unique(all_preds, return_counts=True)))}")

    if predictions_log:
        print(f"\n--- Sample Misclassifications (first 20) ---")
        for p in predictions_log[:20]:
            print(p)

    return overall_acc


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Advanced Acne Model Training')
    sub = parser.add_subparsers(dest='command', help='Command')

    # Classification
    cls_parser = sub.add_parser('classify', help='Train classification model')
    cls_parser.add_argument('--dataset', type=str,
                           default='/mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW')
    cls_parser.add_argument('--output', type=str,
                           default='training_outputs/classification_v2')
    cls_parser.add_argument('--arch', type=str, default='resnet50',
                           choices=['resnet50', 'efficientnet'])
    cls_parser.add_argument('--img-size', type=int, default=128)
    cls_parser.add_argument('--batch-size', type=int, default=32)
    cls_parser.add_argument('--phase1-epochs', type=int, default=40)
    cls_parser.add_argument('--phase2-epochs', type=int, default=30)
    cls_parser.add_argument('--phase3-epochs', type=int, default=20)
    cls_parser.add_argument('--no-mixup', action='store_true')
    cls_parser.add_argument('--no-focal', action='store_true')

    # Detection
    det_parser = sub.add_parser('detect', help='Train detection model')
    det_parser.add_argument('--data', type=str, default='dataset_optimized/data.yaml')
    det_parser.add_argument('--output', type=str, default='training_outputs/detection_v2')
    det_parser.add_argument('--model', type=str, default='yolov8m.pt')
    det_parser.add_argument('--img-size', type=int, default=896)
    det_parser.add_argument('--epochs', type=int, default=100)
    det_parser.add_argument('--batch-size', type=int, default=8)

    # Test
    test_parser = sub.add_parser('test', help='Test trained models')
    test_parser.add_argument('--model-dir', type=str, required=True)
    test_parser.add_argument('--dataset', type=str,
                            default='/mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW')
    test_parser.add_argument('--img-size', type=int, default=128)

    args = parser.parse_args()

    if args.command == 'classify':
        train_classification(
            dataset_path=Path(args.dataset),
            output_dir=Path(args.output),
            architecture=args.arch,
            img_size=args.img_size,
            batch_size=args.batch_size,
            phase1_epochs=args.phase1_epochs,
            phase2_epochs=args.phase2_epochs,
            phase3_epochs=args.phase3_epochs,
            use_mixup=not args.no_mixup,
            use_focal=not args.no_focal,
        )
    elif args.command == 'detect':
        train_detection(
            data_yaml=args.data,
            output_dir=Path(args.output),
            base_model=args.model,
            img_size=args.img_size,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
    elif args.command == 'test':
        test_classification_model(
            model_dir=Path(args.model_dir),
            dataset_path=Path(args.dataset),
            img_size=args.img_size,
        )
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
