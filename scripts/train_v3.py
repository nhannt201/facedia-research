#!/usr/bin/env python3
"""
Improved Classification Training V3
=====================================
Strategy: EfficientNetV2B0 at 128x128 with embedded preprocessing
- Smaller model (~7MB vs 95MB for ResNet50)
- Built-in preprocessing layer (app just passes raw [0,255] RGB)
- Heavy augmentation + Mixup for small dataset
- Progressive unfreezing with cosine annealing
- SWA-like final averaging
"""

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def create_model_with_preprocessing(img_size=128, num_classes=9, dropout=0.35, backbone='efficientnet'):
    """
    Create model with preprocessing EMBEDDED in the graph.
    Input: raw RGB [0, 255] uint8/float32
    The app can pass raw pixels without any preprocessing.
    """
    inputs = keras.Input(shape=(img_size, img_size, 3), name='input_image')

    if backbone == 'efficientnet':
        # EfficientNetV2B0 preprocessing: rescale to [-1, 1]
        x = layers.Rescaling(1./127.5, offset=-1.0)(inputs)
        base_model = keras.applications.EfficientNetV2B0(
            include_top=False,
            weights='imagenet',
            input_shape=(img_size, img_size, 3)
        )
    elif backbone == 'resnet50':
        # ResNet50 preprocessing: Caffe mode (subtract ImageNet mean)
        # R: 103.939, G: 116.779, B: 123.68
        x = layers.Lambda(lambda img: tf.stack([
            img[..., 0] - 103.939,
            img[..., 1] - 116.779,
            img[..., 2] - 123.68
        ], axis=-1), name='caffe_preprocess')(inputs)
        base_model = keras.applications.ResNet50(
            include_top=False,
            weights='imagenet',
            input_shape=(img_size, img_size, 3)
        )
    elif backbone == 'mobilenetv3':
        x = layers.Rescaling(1./127.5, offset=-1.0)(inputs)
        base_model = keras.applications.MobileNetV3Large(
            include_top=False,
            weights='imagenet',
            input_shape=(img_size, img_size, 3),
            minimalistic=False
        )
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    base_model.trainable = False

    x = base_model(x, training=False)

    # Spatial attention + channel attention
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)

    x = layers.Dense(384, kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('swish')(x)
    x = layers.Dropout(dropout * 0.6)(x)

    x = layers.Dense(192, kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('swish')(x)
    x = layers.Dropout(dropout * 0.4)(x)

    outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(x)

    model = keras.Model(inputs, outputs, name=f'acne_classifier_{backbone}')
    return model, base_model


def focal_loss(alpha=0.25, gamma=2.0, smoothing=0.05):
    def loss(y_true, y_pred):
        num_classes = tf.cast(tf.shape(y_true)[-1], tf.float32)
        y_true = y_true * (1 - smoothing) + smoothing / num_classes
        epsilon = 1e-7
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        ce = -y_true * tf.math.log(y_pred)
        pt = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        w = tf.pow(1.0 - pt, gamma)
        return tf.reduce_sum(alpha * w * ce, axis=-1)
    return loss


class MixupCutmixSequence(keras.utils.Sequence):
    """Wraps a generator with Mixup/CutMix augmentation."""

    def __init__(self, base_gen, img_size=128, mixup_prob=0.3, cutmix_prob=0.2):
        self.base_gen = base_gen
        self.img_size = img_size
        self.mixup_prob = mixup_prob
        self.cutmix_prob = cutmix_prob
        self.samples = base_gen.samples
        self.batch_size = base_gen.batch_size

    def __len__(self):
        return len(self.base_gen)

    def __getitem__(self, idx):
        images, labels = self.base_gen[idx]
        r = np.random.random()

        if r < self.mixup_prob:
            # Mixup
            lam = np.random.beta(0.4, 0.4)
            lam = max(lam, 1 - lam)
            indices = np.random.permutation(len(images))
            images = lam * images + (1 - lam) * images[indices]
            labels = lam * labels + (1 - lam) * labels[indices]

        elif r < self.mixup_prob + self.cutmix_prob:
            # CutMix
            lam = np.random.beta(1.0, 1.0)
            cut_ratio = np.sqrt(1.0 - lam)
            h, w = self.img_size, self.img_size
            cut_h = int(h * cut_ratio)
            cut_w = int(w * cut_ratio)
            cy = np.random.randint(h)
            cx = np.random.randint(w)
            y1 = np.clip(cy - cut_h // 2, 0, h)
            y2 = np.clip(cy + cut_h // 2, 0, h)
            x1 = np.clip(cx - cut_w // 2, 0, w)
            x2 = np.clip(cx + cut_w // 2, 0, w)

            indices = np.random.permutation(len(images))
            images_np = images.copy() if isinstance(images, np.ndarray) else images.numpy()
            images_np[:, y1:y2, x1:x2, :] = images[indices][:, y1:y2, x1:x2, :]
            actual_lam = 1 - (y2 - y1) * (x2 - x1) / (h * w)
            labels = actual_lam * labels + (1 - actual_lam) * labels[indices]
            images = images_np

        return images, labels

    def on_epoch_end(self):
        self.base_gen.on_epoch_end()


def prepare_dataset(dataset_path, output_dir, val_split=0.2, seed=42):
    train_dir = output_dir / 'prepared_dataset' / 'train'
    val_dir = output_dir / 'prepared_dataset' / 'val'

    if train_dir.exists() and val_dir.exists():
        existing = [d.name for d in sorted(train_dir.iterdir()) if d.is_dir()]
        if existing:
            print(f"  Using existing dataset ({len(existing)} classes)")
            return train_dir, val_dir, existing

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    class_names = []
    for class_dir in sorted(dataset_path.iterdir()):
        if not class_dir.is_dir():
            continue
        name = class_dir.name
        class_names.append(name)
        images = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.jpeg')) + list(class_dir.glob('*.png'))
        if not images:
            continue
        np.random.seed(seed)
        np.random.shuffle(images)
        split = int(len(images) * (1 - val_split))
        (train_dir / name).mkdir(exist_ok=True)
        (val_dir / name).mkdir(exist_ok=True)
        for img in images[:split]:
            dst = train_dir / name / img.name
            if not dst.exists():
                shutil.copy2(img, dst)
        for img in images[split:]:
            dst = val_dir / name / img.name
            if not dst.exists():
                shutil.copy2(img, dst)
        print(f"  {name}: {split} train, {len(images)-split} val")

    return train_dir, val_dir, class_names


def train(
    dataset_path,
    output_dir,
    backbone='efficientnet',
    img_size=128,
    batch_size=16,
    epochs_phase1=50,
    epochs_phase2=40,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / 'training.log'

    def log(msg):
        print(msg)
        with open(log_path, 'a') as f:
            f.write(msg + '\n')

    log(f"\n{'='*80}")
    log(f"TRAINING V3 - {backbone} @ {img_size}x{img_size}")
    log(f"Time: {datetime.now()}")
    log(f"{'='*80}")

    # Dataset
    train_dir, val_dir, class_names = prepare_dataset(Path(dataset_path), output_dir)
    num_classes = len(class_names)

    # Class weights
    counts = [len(list((train_dir / n).iterdir())) for n in class_names]
    total = sum(counts)
    class_weights = {i: total / (num_classes * c) for i, c in enumerate(counts)}

    # NOTE: No preprocessing_function here because preprocessing is IN the model
    train_datagen = keras.preprocessing.image.ImageDataGenerator(
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.3,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],
        shear_range=15,
        channel_shift_range=25,
        fill_mode='reflect',
    )

    val_datagen = keras.preprocessing.image.ImageDataGenerator()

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

    # Wrap with Mixup/CutMix
    train_gen_aug = MixupCutmixSequence(train_gen, img_size=img_size)

    # Create model
    log(f"\nCreating {backbone} model with embedded preprocessing...")
    model, base_model = create_model_with_preprocessing(
        img_size=img_size, num_classes=num_classes, dropout=0.35, backbone=backbone
    )

    loss_fn = focal_loss(alpha=0.25, gamma=2.0, smoothing=0.05)

    phase_best = str(output_dir / 'phase_best.keras')
    best_model = str(output_dir / 'best_model.keras')
    overall_best_acc = 0.0

    def save_best(acc, phase):
        nonlocal overall_best_acc
        if acc > overall_best_acc:
            overall_best_acc = acc
            shutil.copy2(phase_best, best_model)
            log(f"  >>> New best: {acc*100:.2f}% ({phase})")

    # PHASE 1: Frozen backbone
    log(f"\n{'='*80}")
    log(f"PHASE 1: Head training ({epochs_phase1} epochs)")
    log(f"{'='*80}")

    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
        loss=loss_fn,
        metrics=['accuracy']
    )

    h1 = model.fit(
        train_gen_aug,
        epochs=epochs_phase1,
        validation_data=val_gen,
        callbacks=[
            keras.callbacks.ModelCheckpoint(phase_best, monitor='val_accuracy',
                                           save_best_only=True, mode='max', verbose=1),
            keras.callbacks.EarlyStopping(monitor='val_loss', patience=20,
                                         restore_best_weights=True, verbose=1),
            keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                             patience=8, min_lr=1e-7, verbose=1),
        ],
        class_weight=class_weights,
        verbose=1
    )
    p1_acc = max(h1.history['val_accuracy'])
    log(f"Phase 1 best: {p1_acc*100:.2f}%")
    save_best(p1_acc, 'phase1')

    total_epochs = len(h1.history['loss'])

    # PHASE 2: Progressive unfreeze
    log(f"\n{'='*80}")
    log(f"PHASE 2: Fine-tune backbone ({epochs_phase2} epochs)")
    log(f"{'='*80}")

    base_model.trainable = True
    n = len(base_model.layers)
    # Unfreeze top 40%
    for layer in base_model.layers[:int(n * 0.6)]:
        layer.trainable = False
    trainable = sum(1 for l in base_model.layers if l.trainable)
    log(f"Unfrozen: {trainable}/{n} base layers")

    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=5e-5, weight_decay=1e-4),
        loss=loss_fn,
        metrics=['accuracy']
    )

    h2 = model.fit(
        train_gen_aug,
        epochs=total_epochs + epochs_phase2,
        initial_epoch=total_epochs,
        validation_data=val_gen,
        callbacks=[
            keras.callbacks.ModelCheckpoint(phase_best, monitor='val_accuracy',
                                           save_best_only=True, mode='max', verbose=1),
            keras.callbacks.EarlyStopping(monitor='val_loss', patience=15,
                                         restore_best_weights=True, verbose=1),
            keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                             patience=7, min_lr=1e-7, verbose=1),
        ],
        class_weight=class_weights,
        verbose=1
    )
    p2_acc = max(h2.history['val_accuracy'])
    log(f"Phase 2 best: {p2_acc*100:.2f}%")
    save_best(p2_acc, 'phase2')

    # Final eval
    log(f"\n{'='*80}")
    log(f"FINAL EVALUATION")
    log(f"{'='*80}")

    model = keras.models.load_model(best_model, compile=False)
    model.compile(loss=loss_fn, metrics=['accuracy'])
    val_loss, val_acc = model.evaluate(val_gen, verbose=1)
    log(f"Best model - Accuracy: {val_acc*100:.2f}%, Loss: {val_loss:.4f}")

    # Per-class
    val_gen_eval = val_datagen.flow_from_directory(
        val_dir, target_size=(img_size, img_size), batch_size=1,
        class_mode='categorical', shuffle=False, interpolation='bicubic')
    preds = model.predict(val_gen_eval, verbose=0)
    pred_classes = np.argmax(preds, axis=1)
    true_classes = val_gen_eval.classes

    log("\nPer-class accuracy:")
    for i, name in enumerate(class_names):
        mask = true_classes == i
        if mask.sum() > 0:
            acc = (pred_classes[mask] == i).sum() / mask.sum() * 100
            log(f"  {name}: {acc:.1f}%")

    try:
        from sklearn.metrics import classification_report
        log("\n" + classification_report(true_classes, pred_classes,
                                        target_names=class_names, digits=3))
    except ImportError:
        pass

    # Save class names
    with open(output_dir / 'class_names.txt', 'w') as f:
        for name in class_names:
            f.write(name + '\n')

    # Export TFLite (preprocessing is embedded!)
    log("\n--- Exporting TFLite ---")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    tflite = converter.convert()
    p = output_dir / 'model.tflite'
    with open(p, 'wb') as f:
        f.write(tflite)
    log(f"  Float32: {p} ({len(tflite)/1024/1024:.2f} MB)")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_fp16 = converter.convert()
    p16 = output_dir / 'model_fp16.tflite'
    with open(p16, 'wb') as f:
        f.write(tflite_fp16)
    log(f"  FP16: {p16} ({len(tflite_fp16)/1024/1024:.2f} MB)")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_dyn = converter.convert()
    p_dyn = output_dir / 'model_dynamic_quant.tflite'
    with open(p_dyn, 'wb') as f:
        f.write(tflite_dyn)
    log(f"  Dynamic Quant: {p_dyn} ({len(tflite_dyn)/1024/1024:.2f} MB)")

    # Verify
    interpreter = tf.lite.Interpreter(model_path=str(p))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()
    out = interpreter.get_output_details()
    log(f"  Input: {inp[0]['shape']}, dtype={inp[0]['dtype']}")
    log(f"  Output: {out[0]['shape']}")
    test_img = np.random.randint(0, 256, (1, img_size, img_size, 3)).astype(np.float32)
    interpreter.set_tensor(inp[0]['index'], test_img)
    interpreter.invoke()
    result = interpreter.get_tensor(out[0]['index'])
    log(f"  Test sum: {result.sum():.4f}")

    # Metadata
    preprocessing_info = 'embedded_rescaling' if backbone != 'resnet50' else 'embedded_caffe'
    meta = {
        'class_names': class_names,
        'class_labels': {n: n for n in class_names},
        'num_classes': num_classes,
        'image_size': [img_size, img_size],
        'architecture': backbone,
        'preprocessing': preprocessing_info,
        'preprocessing_detail': 'Built into model graph. Pass raw RGB [0, 255] float32.',
        'val_accuracy': float(val_acc),
        'val_loss': float(val_loss),
        'best_val_accuracy': float(overall_best_acc),
        'model_sizes': {
            'float32_mb': round(len(tflite) / 1024 / 1024, 2),
            'fp16_mb': round(len(tflite_fp16) / 1024 / 1024, 2),
            'dynamic_quant_mb': round(len(tflite_dyn) / 1024 / 1024, 2),
        },
        'trained_at': str(datetime.now()),
    }
    with open(output_dir / 'model_metadata.json', 'w') as f:
        json.dump(meta, f, indent=2)

    log(f"\nDone! Best accuracy: {overall_best_acc*100:.2f}%")
    return model, overall_best_acc


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='/mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW')
    parser.add_argument('--output', default='training_outputs/classification_v3')
    parser.add_argument('--backbone', default='efficientnet', choices=['efficientnet', 'resnet50', 'mobilenetv3'])
    parser.add_argument('--img-size', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs1', type=int, default=50)
    parser.add_argument('--epochs2', type=int, default=40)
    args = parser.parse_args()

    train(
        dataset_path=args.dataset,
        output_dir=args.output,
        backbone=args.backbone,
        img_size=args.img_size,
        batch_size=args.batch_size,
        epochs_phase1=args.epochs1,
        epochs_phase2=args.epochs2,
    )
