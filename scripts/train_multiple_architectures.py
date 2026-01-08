#!/usr/bin/env python3
"""
Train 3 different architectures và compare kết quả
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
import json


def create_efficient_128_model(num_classes=9, dropout_rate=0.3):
    """EfficientNetV2B0 + 128x128"""
    base = keras.applications.EfficientNetV2B0(
        include_top=False,
        weights='imagenet',
        input_shape=(128, 128, 3)
    )
    base.trainable = False
    
    inputs = keras.Input(shape=(128, 128, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate * 0.8)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(dropout_rate * 0.6)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return keras.Model(inputs, outputs), base


def create_mobilenet_heavy_aug_model(num_classes=9, dropout_rate=0.25):
    """MobileNetV3-Small + 96x96 + HEAVY augmentation"""
    base = keras.applications.MobileNetV3Small(
        include_top=False,
        weights='imagenet',
        input_shape=(96, 96, 3),
        minimalistic=False
    )
    base.trainable = False
    
    inputs = keras.Input(shape=(96, 96, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate * 0.8)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return keras.Model(inputs, outputs), base


def create_resnet_128_model(num_classes=9, dropout_rate=0.3):
    """ResNet50 + 128x128"""
    base = keras.applications.ResNet50(
        include_top=False,
        weights='imagenet',
        input_shape=(128, 128, 3)
    )
    base.trainable = False
    
    inputs = keras.Input(shape=(128, 128, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate * 0.8)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(dropout_rate * 0.6)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return keras.Model(inputs, outputs), base


def focal_loss(alpha=0.25, gamma=2.0):
    """Focal loss for handling class imbalance"""
    from keras import ops
    def loss(y_true, y_pred):
        epsilon = 1e-7
        y_pred = ops.clip(y_pred, epsilon, 1.0 - epsilon)
        cross_entropy = -y_true * ops.log(y_pred)
        pt = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        focal_weight = ops.power(1.0 - pt, gamma)
        focal_cross_entropy = alpha * focal_weight * cross_entropy
        return ops.sum(focal_cross_entropy, axis=-1)
    return loss


def train_experiment(
    experiment_name: str,
    model_fn,
    img_size: tuple,
    preprocess_fn,
    heavy_aug: bool,
    dataset_path: Path,
    output_dir: Path,
    epochs=50,
    fine_tune_epochs=30,
    batch_size=32
):
    """Train 1 experiment"""
    
    print(f"\n{'='*80}")
    print(f"EXPERIMENT: {experiment_name}")
    print(f"{'='*80}")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / 'training.log'
    
    def log(msg):
        print(msg)
        with open(log_file, 'a') as f:
            f.write(msg + '\n')
    
    log(f"Start: {datetime.now()}")
    log(f"Image size: {img_size}")
    log(f"Heavy augmentation: {heavy_aug}")
    
    # Prepare dataset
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
        
        images = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png'))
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
    
    num_classes = len(class_names)
    log(f"Classes: {num_classes}")
    
    # Class weights
    train_counts = [class_counts[c]['train'] for c in class_names]
    total_train = sum(train_counts)
    class_weights = {i: total_train / (num_classes * count) for i, count in enumerate(train_counts)}
    
    # Data generators
    if heavy_aug:
        log("Using HEAVY augmentation")
        train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            preprocessing_function=preprocess_fn,
            rotation_range=30,  # More rotation
            width_shift_range=0.25,  # More shift
            height_shift_range=0.25,
            zoom_range=0.3,  # More zoom
            horizontal_flip=True,
            vertical_flip=True,  # Add vertical flip
            brightness_range=[0.7, 1.3],  # More brightness
            fill_mode='reflect',
            shear_range=0.2  # Add shear
        )
    else:
        log("Using MODERATE augmentation")
        train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            preprocessing_function=preprocess_fn,
            rotation_range=20,
            width_shift_range=0.15,
            height_shift_range=0.15,
            zoom_range=0.2,
            horizontal_flip=True,
            brightness_range=[0.8, 1.2],
            fill_mode='reflect'
        )
    
    val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=preprocess_fn
    )
    
    train_gen = train_datagen.flow_from_directory(
        train_dir, target_size=img_size, batch_size=batch_size,
        class_mode='categorical', shuffle=True
    )
    
    val_gen = val_datagen.flow_from_directory(
        val_dir, target_size=img_size, batch_size=batch_size,
        class_mode='categorical', shuffle=False
    )
    
    # Create model
    model, base_model = model_fn(num_classes=num_classes)
    
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.0001),
        loss=focal_loss(alpha=0.25, gamma=2.0),
        metrics=['accuracy']
    )
    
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
        )
    ]
    
    # Phase 1
    log(f"\nPHASE 1: Train top ({epochs} epochs)")
    history1 = model.fit(
        train_gen, epochs=epochs, validation_data=val_gen,
        callbacks=callbacks, class_weight=class_weights, verbose=2
    )
    
    # Phase 2
    log(f"\nPHASE 2: Fine-tune ({fine_tune_epochs} epochs)")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-5, weight_decay=0.0001),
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
        verbose=2
    )
    
    # Evaluate
    val_loss, val_acc = model.evaluate(val_gen, verbose=0)
    log(f"\nFinal: val_acc={val_acc*100:.2f}%, val_loss={val_loss:.4f}")
    
    # Export TFLite
    log("Exporting TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open(output_dir / 'model.tflite', 'wb') as f:
        f.write(tflite_model)
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_fp16 = converter.convert()
    with open(output_dir / 'model_fp16.tflite', 'wb') as f:
        f.write(tflite_fp16)
    
    # Save metadata
    with open(output_dir / 'class_names.txt', 'w') as f:
        for name in class_names:
            f.write(f"{name}\n")
    
    metadata = {
        'experiment': experiment_name,
        'class_names': class_names,
        'class_labels': {name: name for name in class_names},
        'num_classes': num_classes,
        'image_size': list(img_size),
        'val_accuracy': float(val_acc),
        'val_loss': float(val_loss),
        'heavy_augmentation': heavy_aug
    }
    
    with open(output_dir / 'model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    log(f"Complete: {datetime.now()}\n")
    
    return {
        'name': experiment_name,
        'val_acc': val_acc,
        'val_loss': val_loss,
        'output_dir': output_dir
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str,
                        default='/mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--fine-tune-epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"❌ Dataset not found: {dataset_path}")
        sys.exit(1)
    
    base_output = Path('training_outputs')
    
    experiments = [
        {
            'name': 'efficient_128x128',
            'model_fn': create_efficient_128_model,
            'img_size': (128, 128),
            'preprocess_fn': tf.keras.applications.efficientnet_v2.preprocess_input,
            'heavy_aug': False,
            'output_dir': base_output / 'classification_efficient_128'
        },
        {
            'name': 'mobilenet_96x96_heavy_aug',
            'model_fn': create_mobilenet_heavy_aug_model,
            'img_size': (96, 96),
            'preprocess_fn': tf.keras.applications.mobilenet_v3.preprocess_input,
            'heavy_aug': True,
            'output_dir': base_output / 'classification_mobile_96_heavy'
        },
        {
            'name': 'resnet50_128x128',
            'model_fn': create_resnet_128_model,
            'img_size': (128, 128),
            'preprocess_fn': tf.keras.applications.resnet.preprocess_input,
            'heavy_aug': False,
            'output_dir': base_output / 'classification_resnet_128'
        }
    ]
    
    print("\n" + "="*80)
    print("TRAINING 3 EXPERIMENTS")
    print("="*80)
    print("1. EfficientNetV2B0 + 128x128 (moderate aug)")
    print("2. MobileNetV3-Small + 96x96 (HEAVY aug)")
    print("3. ResNet50 + 128x128 (moderate aug)")
    print("="*80 + "\n")
    
    results = []
    for exp in experiments:
        result = train_experiment(
            experiment_name=exp['name'],
            model_fn=exp['model_fn'],
            img_size=exp['img_size'],
            preprocess_fn=exp['preprocess_fn'],
            heavy_aug=exp['heavy_aug'],
            dataset_path=dataset_path,
            output_dir=exp['output_dir'],
            epochs=args.epochs,
            fine_tune_epochs=args.fine_tune_epochs,
            batch_size=args.batch_size
        )
        results.append(result)
    
    # Compare results
    print("\n" + "="*80)
    print("COMPARISON")
    print("="*80)
    
    results_sorted = sorted(results, key=lambda x: x['val_acc'], reverse=True)
    
    for i, r in enumerate(results_sorted, 1):
        print(f"{i}. {r['name']}: {r['val_acc']*100:.2f}% acc, {r['val_loss']:.4f} loss")
    
    best = results_sorted[0]
    print(f"\n🏆 BEST: {best['name']} ({best['val_acc']*100:.2f}%)")
    
    # Copy best model to API
    api_model_dir = Path('api/models/classification')
    api_model_dir.mkdir(parents=True, exist_ok=True)
    
    shutil.copy2(
        best['output_dir'] / 'model.tflite',
        api_model_dir / 'model.tflite'
    )
    shutil.copy2(
        best['output_dir'] / 'model_metadata.json',
        api_model_dir / 'model_metadata.json'
    )
    
    print(f"✅ Copied best model to {api_model_dir}")
    print(f"\nTest with:")
    print(f"  cd api && python test_model_directly.py")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
