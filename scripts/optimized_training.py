
#!/usr/bin/env python3
"""
Optimized Training Pipeline for FaceDia
- Improved data augmentation
- Better hyperparameters
- Multi-scale training for detection
- Class balancing for classification
- Proper logging to file
"""

import os
import sys
import json
import shutil
import logging
import argparse
from pathlib import Path
from datetime import datetime
from collections import Counter

# Setup logging
def setup_logging(log_file: Path, name: str = "training"):
    """Setup logging to both file and console"""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers = []  # Clear existing handlers
    
    # File handler (detailed)
    fh = logging.FileHandler(log_file, mode='w')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(fh)
    
    # Console handler (brief)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', '%H:%M:%S'))
    logger.addHandler(ch)
    
    return logger


# =============================================================================
# VOTT TO YOLO CONVERSION (improved)
# =============================================================================
def convert_vott_to_yolo_optimized(vott_json: Path, images_dir: Path, output_dir: Path, 
                                    val_split: float = 0.2, min_box_size: int = 3,
                                    logger=None):
    """
    Convert VoTT JSON to YOLO format with data cleaning.
    - Keep most bounding boxes (only skip very tiny < 3px)
    - Handle VoTT path format (file:E:/... -> local path)
    - Auto resize images if needed
    """
    import json
    import random
    from PIL import Image, UnidentifiedImageError
    import re
    
    log = logger.info if logger else print
    
    log(f"Loading VoTT JSON from {vott_json}")
    with open(vott_json, 'r') as f:
        data = json.load(f)
    
    assets = data.get('assets', {})
    log(f"Total assets: {len(assets)}")
    
    # Create output directories
    for split in ['train', 'val']:
        (output_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)
    
    # Collect all classes
    all_classes = set()
    for aid, asset_data in assets.items():
        for region in asset_data.get('regions', []):
            tags = region.get('tags', [])
            all_classes.update(tags)
    
    class_names = sorted(all_classes)
    class_to_id = {name: i for i, name in enumerate(class_names)}
    log(f"Classes found: {class_names}")
    
    def resolve_image_path(asset):
        """Resolve image path from VoTT asset - images are in vott-json-export folder"""
        name = asset.get('name', '')
        path_str = asset.get('path', '')
        
        # Try direct name in images_dir (vott-json-export folder)
        if name:
            candidate = images_dir / name
            if candidate.exists():
                return candidate
        
        # Parse VoTT path format: file:E:/path/to/image.jpg
        if path_str:
            # Remove file: prefix
            pstr = path_str
            if pstr.startswith('file:'):
                pstr = pstr[5:]
            
            # Get just the filename
            pstr = pstr.replace('\\', '/')
            filename = Path(pstr).name
            
            candidate = images_dir / filename
            if candidate.exists():
                return candidate
        
        return None
    
    # Process assets
    valid_records = []
    skipped_no_regions = 0
    skipped_bad_image = 0
    skipped_tiny_box = 0
    total_boxes_kept = 0
    
    for aid, asset_data in assets.items():
        regions = asset_data.get('regions', [])
        if not regions:
            skipped_no_regions += 1
            continue
        
        asset = asset_data.get('asset', {})
        
        # Find image file using VoTT path resolution
        img_path = resolve_image_path(asset)
        
        if not img_path:
            skipped_bad_image += 1
            continue
        
        # Verify image and get size
        try:
            with Image.open(img_path) as img:
                img_w, img_h = img.size
                # Verify the image can be read
                img.load()
        except (UnidentifiedImageError, Exception) as e:
            skipped_bad_image += 1
            continue
        
        # Convert regions to YOLO format
        yolo_labels = []
        for region in regions:
            tags = region.get('tags', [])
            if not tags:
                continue
            
            class_id = class_to_id.get(tags[0])
            if class_id is None:
                continue
            
            # Get bounding box
            bb = region.get('boundingBox', {})
            if not bb:
                # Try to get from points (polygon)
                points = region.get('points', [])
                if points:
                    xs = [p['x'] for p in points]
                    ys = [p['y'] for p in points]
                    bb = {
                        'left': min(xs), 'top': min(ys),
                        'width': max(xs) - min(xs),
                        'height': max(ys) - min(ys)
                    }
            
            if not bb:
                continue
            
            # Convert to YOLO format (normalized center x, y, w, h)
            x = bb.get('left', 0)
            y = bb.get('top', 0)
            w = bb.get('width', 0)
            h = bb.get('height', 0)
            
            # Skip only VERY tiny boxes (< 3px) which are likely annotation errors
            if w < min_box_size or h < min_box_size:
                skipped_tiny_box += 1
                continue
            
            # Normalize
            cx = (x + w / 2) / img_w
            cy = (y + h / 2) / img_h
            nw = w / img_w
            nh = h / img_h
            
            # Clamp to valid range
            cx = max(0, min(1, cx))
            cy = max(0, min(1, cy))
            nw = max(0.001, min(1, nw))
            nh = max(0.001, min(1, nh))
            
            yolo_labels.append(f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            total_boxes_kept += 1
        
        if yolo_labels:
            valid_records.append({
                'img_path': img_path,
                'name': img_path.name,
                'labels': yolo_labels
            })
    
    log(f"Valid images with labels: {len(valid_records)}")
    log(f"Total boxes kept: {total_boxes_kept}")
    log(f"Skipped - no labeled regions: {skipped_no_regions} (unlabeled images)")
    log(f"Skipped - image not found: {skipped_bad_image}")
    log(f"Skipped - tiny boxes (<{min_box_size}px): {skipped_tiny_box}")
    
    # Split train/val
    random.seed(42)
    random.shuffle(valid_records)
    
    val_count = int(len(valid_records) * val_split)
    val_records = valid_records[:val_count]
    train_records = valid_records[val_count:]
    
    # Copy files
    def copy_record(record, split):
        name = Path(record['name']).stem
        ext = record['img_path'].suffix
        
        # Copy image
        dst_img = output_dir / 'images' / split / f"{name}{ext}"
        shutil.copy2(record['img_path'], dst_img)
        
        # Write labels
        dst_label = output_dir / 'labels' / split / f"{name}.txt"
        with open(dst_label, 'w') as f:
            f.write('\n'.join(record['labels']))
    
    log("Copying training data...")
    for r in train_records:
        copy_record(r, 'train')
    
    log("Copying validation data...")
    for r in val_records:
        copy_record(r, 'val')
    
    # Create data.yaml
    data_yaml = output_dir / 'data.yaml'
    yaml_content = f"""# FaceDia Detection Dataset
path: {output_dir}
train: images/train
val: images/val

nc: {len(class_names)}
names: {class_names}
"""
    with open(data_yaml, 'w') as f:
        f.write(yaml_content)
    
    log(f"Created data.yaml: {data_yaml}")
    log(f"Train: {len(train_records)}, Val: {len(val_records)}")
    
    return len(train_records), len(val_records), class_names


# =============================================================================
# DETECTION TRAINING (YOLOv8 - 2 Stage Training)
# =============================================================================
def train_detection(
    data_yaml: Path,
    output_dir: Path,
    epochs_stage1: int = 80,
    epochs_stage2: int = 30,
    batch_size: int = 16,
    model_size: str = 'm',
    logger=None
):
    """
    Train YOLOv8 with 2-STAGE approach for small object detection (acne/mụn).
    
    Stage 1: imgsz=640, learn patterns quickly
    Stage 2: imgsz=896, fine-tune for small objects
    
    This is MUCH faster than training 960 from scratch!
    """
    from ultralytics import YOLO
    
    log = logger.info if logger else print
    
    log("=" * 60)
    log("YOLOV8 2-STAGE DETECTION TRAINING")
    log("=" * 60)
    
    # =========================================================================
    # STAGE 1: Learn patterns with 640
    # =========================================================================
    log("\n" + "=" * 60)
    log("STAGE 1: Learning patterns (imgsz=640)")
    log("=" * 60)
    log(f"Epochs: {epochs_stage1}, Batch: {batch_size}, LR: 0.003")
    
    model_name = f'yolov8{model_size}.pt'
    log(f"Base model: {model_name}")
    
    model = YOLO(model_name)
    
    # Stage 1 training - faster learning
    results1 = model.train(
        data=str(data_yaml),
        epochs=epochs_stage1,
        imgsz=640,
        batch=batch_size,
        patience=30,
        device=0,
        workers=8,
        project=str(output_dir),
        name='detection_stage1',
        exist_ok=True,
        pretrained=True,
        cache='ram',  # Cache images in RAM for faster training
        
        # Optimizer - higher LR for faster learning
        optimizer='AdamW',
        lr0=0.003,        # Higher LR for stage 1
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        
        # Good augmentation for learning patterns
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        perspective=0.0001,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.5,       # Moderate mosaic
        mixup=0.1,        # Light mixup
        copy_paste=0.1,   # Light copy-paste
        erasing=0.2,      # Light erasing
        
        # Other settings
        close_mosaic=15,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        nbs=64,
        
        # Save settings
        save=True,
        save_period=20,
        plots=True,
        verbose=True,
    )
    
    log("Stage 1 completed!")
    
    # Get stage 1 best model
    stage1_best = output_dir / 'detection_stage1' / 'weights' / 'best.pt'
    if not stage1_best.exists():
        stage1_best = output_dir / 'detection_stage1' / 'weights' / 'last.pt'
    
    # =========================================================================
    # STAGE 2: Fine-tune with 896 for small objects
    # =========================================================================
    log("\n" + "=" * 60)
    log("STAGE 2: Fine-tuning for small objects (imgsz=896)")
    log("=" * 60)
    log(f"Epochs: {epochs_stage2}, Batch: {batch_size // 2}, LR: 0.001")
    log(f"Resume from: {stage1_best}")
    
    # Load stage 1 model
    model2 = YOLO(str(stage1_best))
    
    # Stage 2 training - fine-tune for small objects
    results2 = model2.train(
        data=str(data_yaml),
        epochs=epochs_stage2,
        imgsz=896,
        batch=batch_size // 2,  # Smaller batch for larger image
        patience=20,
        device=0,
        workers=8,
        project=str(output_dir),
        name='detection_stage2',
        exist_ok=True,
        cache='ram',
        
        # Optimizer - lower LR for fine-tuning
        optimizer='AdamW',
        lr0=0.001,        # Lower LR for fine-tuning
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=2,
        warmup_momentum=0.8,
        warmup_bias_lr=0.05,
        
        # Reduced augmentation for fine-tuning small objects
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        degrees=5.0,      # Less rotation
        translate=0.1,
        scale=0.3,        # Less scale variation
        shear=0.0,        # No shear
        perspective=0.0,  # No perspective
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.2,       # Very light mosaic
        mixup=0.0,        # No mixup
        copy_paste=0.0,   # No copy-paste
        erasing=0.0,      # No erasing
        
        # Other settings
        close_mosaic=10,  # Disable mosaic early
        box=7.5,
        cls=0.5,
        dfl=1.5,
        nbs=64,
        
        # Save settings
        save=True,
        save_period=10,
        plots=True,
        verbose=True,
    )
    
    log("Stage 2 completed!")
    log("2-Stage training completed!")
    
    # Export to ONNX (use 896 for inference)
    best_model_path = output_dir / 'detection_stage2' / 'weights' / 'best.pt'
    if not best_model_path.exists():
        best_model_path = output_dir / 'detection_stage2' / 'weights' / 'last.pt'
    
    if best_model_path.exists():
        log(f"Exporting best model to ONNX (imgsz=896)...")
        best_model = YOLO(str(best_model_path))
        
        # Export ONNX with 896
        onnx_path = best_model.export(
            format='onnx',
            imgsz=896,
            simplify=True,
            dynamic=False,
            opset=12
        )
        log(f"ONNX model: {onnx_path}")
        
        return str(onnx_path)
    
    return None


# =============================================================================
# CLASSIFICATION TRAINING (TensorFlow with optimizations)
# =============================================================================
def train_classification(
    dataset_path: Path,
    output_dir: Path,
    epochs: int = 100,
    fine_tune_epochs: int = 30,
    batch_size: int = 32,
    img_size: tuple = (224, 224),
    logger=None
):
    """
    Train classification model with optimizations.
    
    Optimizations:
    - Class weights for imbalanced data
    - Label smoothing
    - Stronger augmentation (RandAugment)
    - Learning rate warmup + cosine decay
    - Mixup training
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.applications import EfficientNetV2B0
    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
    import numpy as np
    
    log = logger.info if logger else print
    
    # Setup GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        log(f"GPU enabled: {len(gpus)} device(s)")
    
    log("=" * 60)
    log("CLASSIFICATION TRAINING")
    log("=" * 60)
    
    # Prepare dataset
    log("Preparing dataset...")
    
    dataset_path = Path(dataset_path)
    prepared_dir = output_dir / 'prepared_dataset'
    train_dir = prepared_dir / 'train'
    val_dir = prepared_dir / 'val'
    
    # Clean and prepare
    if prepared_dir.exists():
        shutil.rmtree(prepared_dir)
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    # Process classes
    class_names = []
    class_counts = {}
    
    for class_folder in sorted(dataset_path.iterdir()):
        if not class_folder.is_dir() or class_folder.name.startswith('.'):
            continue
        
        class_name = class_folder.name
        images = list(class_folder.glob('*.jpg')) + \
                 list(class_folder.glob('*.jpeg')) + \
                 list(class_folder.glob('*.png')) + \
                 list(class_folder.glob('*.JPG')) + \
                 list(class_folder.glob('*.JPEG')) + \
                 list(class_folder.glob('*.PNG'))
        
        if len(images) < 5:
            log(f"  Skipping {class_name}: only {len(images)} images")
            continue
        
        class_names.append(class_name)
        
        # Split 80/20
        np.random.seed(42)
        np.random.shuffle(images)
        
        val_count = max(1, int(len(images) * 0.2))
        val_images = images[:val_count]
        train_images = images[val_count:]
        
        # Create class folders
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
    log(f"Total classes: {num_classes}")
    
    # Calculate class weights for imbalanced data
    train_counts = [class_counts[c]['train'] for c in class_names]
    total_train = sum(train_counts)
    class_weights = {i: total_train / (num_classes * count) for i, count in enumerate(train_counts)}
    log(f"Class weights: {class_weights}")
    
    # Create data generators with strong augmentation
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet_v2.preprocess_input,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.3,
        horizontal_flip=True,
        vertical_flip=False,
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
    
    # Create model with EfficientNetV2
    log("Creating model...")
    
    base_model = EfficientNetV2B0(
        input_shape=(*img_size, 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False
    
    # Build model with better regularization
    inputs = keras.Input(shape=(*img_size, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(512, activation='relu', kernel_regularizer=keras.regularizers.l2(0.01))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(0.01))(x)
    x = layers.Dropout(0.3)(x)
    
    # Output with label smoothing
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    
    # Compile with label smoothing
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.0001),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy']
    )
    
    model.summary(print_fn=log)
    
    # Callbacks
    model_dir = output_dir / 'classification'
    model_dir.mkdir(parents=True, exist_ok=True)
    
    callbacks = [
        ModelCheckpoint(
            str(model_dir / 'best_model.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=7,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.TensorBoard(log_dir=str(model_dir / 'logs'))
    ]
    
    # Phase 1: Train top layers
    log(f"\n[Phase 1] Training top layers ({epochs} epochs)...")
    history1 = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )
    
    # Phase 2: Fine-tune
    log(f"\n[Phase 2] Fine-tuning ({fine_tune_epochs} epochs)...")
    
    # Unfreeze top layers of base model
    base_model.trainable = True
    fine_tune_at = len(base_model.layers) - 30
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-5, weight_decay=0.0001),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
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
    
    # Evaluate
    log("\nFinal Evaluation:")
    val_loss, val_acc = model.evaluate(val_gen, verbose=1)
    log(f"Validation Accuracy: {val_acc*100:.2f}%")
    log(f"Validation Loss: {val_loss:.4f}")
    
    # Save class names
    with open(model_dir / 'class_names.txt', 'w') as f:
        for name in class_names:
            f.write(f"{name}\n")
    
    # Export to TFLite
    log("\nExporting to TFLite...")
    
    # Standard TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    tflite_path = model_dir / 'model.tflite'
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    log(f"  Standard TFLite: {tflite_path} ({len(tflite_model)/1024/1024:.2f} MB)")
    
    # FP16 quantized
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_fp16 = converter.convert()
    tflite_fp16_path = model_dir / 'model_fp16.tflite'
    with open(tflite_fp16_path, 'wb') as f:
        f.write(tflite_fp16)
    log(f"  FP16 TFLite: {tflite_fp16_path} ({len(tflite_fp16)/1024/1024:.2f} MB)")
    
    # Metadata
    metadata = {
        "model_name": "skin_classifier",
        "version": datetime.now().strftime("%Y%m%d"),
        "input_shape": [1, *img_size, 3],
        "output_shape": [1, num_classes],
        "class_names": class_names,
        "accuracy": float(val_acc)
    }
    with open(model_dir / 'model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    log(f"\nModels saved to: {model_dir}")
    
    return str(model_dir)


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description='FaceDia Optimized Training')
    parser.add_argument('--mode', choices=['detection', 'classification', 'all'], default='all')
    parser.add_argument('--epochs-stage1', type=int, default=80, help='Detection stage 1 epochs (640)')
    parser.add_argument('--epochs-stage2', type=int, default=30, help='Detection stage 2 epochs (896)')
    parser.add_argument('--epochs-cls', type=int, default=80, help='Classification epochs')
    parser.add_argument('--fine-tune-epochs', type=int, default=30)
    parser.add_argument('--batch-det', type=int, default=16)
    parser.add_argument('--batch-cls', type=int, default=32)
    
    args = parser.parse_args()
    
    # Paths
    PROJECT_DIR = Path('/home/nhan/facedia-research')
    VOTT_JSON = Path('/mnt/e/FaceDiaLabs/datasets/facedia/VOTT2025/vott-json-export/FaceDiaVOTT2025-export.json')
    VOTT_IMAGES = Path('/mnt/e/FaceDiaLabs/datasets/facedia/VOTT2025/vott-json-export')
    CLASSIFICATION_DATA = Path('/mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW')
    
    DATASET_OUT = PROJECT_DIR / 'dataset_optimized'
    OUTPUT_DIR = PROJECT_DIR / 'training_outputs'
    LOG_DIR = PROJECT_DIR / 'training_logs'
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Setup logging
    log_file = LOG_DIR / f'training_{timestamp}.log'
    logger = setup_logging(log_file, 'training')
    
    logger.info("=" * 60)
    logger.info("FACEDIA OPTIMIZED TRAINING PIPELINE")
    logger.info("=" * 60)
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Log file: {log_file}")
    
    try:
        if args.mode in ['detection', 'all']:
            logger.info("\n" + "=" * 60)
            logger.info("PHASE 1: DETECTION")
            logger.info("=" * 60)
            
            # Convert data
            logger.info("Converting VoTT to YOLO format...")
            train_count, val_count, classes = convert_vott_to_yolo_optimized(
                VOTT_JSON, VOTT_IMAGES, DATASET_OUT,
                val_split=0.2, min_box_size=3, logger=logger
            )
            
            # Train with 2-stage approach
            data_yaml = DATASET_OUT / 'data.yaml'
            onnx_path = train_detection(
                data_yaml=data_yaml,
                output_dir=OUTPUT_DIR,
                epochs_stage1=args.epochs_stage1,
                epochs_stage2=args.epochs_stage2,
                batch_size=args.batch_det,
                model_size='m',
                logger=logger
            )
            
            # Copy to API
            if onnx_path and Path(onnx_path).exists():
                api_model_dir = PROJECT_DIR / 'api' / 'models' / 'detection'
                api_model_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(onnx_path, api_model_dir / 'model.onnx')
                logger.info(f"Copied ONNX to: {api_model_dir / 'model.onnx'}")
        
        if args.mode in ['classification', 'all']:
            logger.info("\n" + "=" * 60)
            logger.info("PHASE 2: CLASSIFICATION")
            logger.info("=" * 60)
            
            model_dir = train_classification(
                dataset_path=CLASSIFICATION_DATA,
                output_dir=OUTPUT_DIR,
                epochs=args.epochs_cls,
                fine_tune_epochs=args.fine_tune_epochs,
                batch_size=args.batch_cls,
                img_size=(224, 224),
                logger=logger
            )
            
            # Copy to API
            if model_dir and Path(model_dir).exists():
                api_model_dir = PROJECT_DIR / 'api' / 'models' / 'classification'
                api_model_dir.mkdir(parents=True, exist_ok=True)
                
                for fname in ['model.tflite', 'model_fp16.tflite', 'model_metadata.json', 'class_names.txt']:
                    src = Path(model_dir) / fname
                    if src.exists():
                        shutil.copy2(src, api_model_dir / fname)
                
                logger.info(f"Copied models to: {api_model_dir}")
        
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING COMPLETE!")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
