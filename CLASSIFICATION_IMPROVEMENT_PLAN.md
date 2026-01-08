"""
CLASSIFICATION TRAINING IMPROVEMENT ANALYSIS
=============================================

CURRENT PROBLEMS (Confirmed by test_real_image.py):
✅ All 8 detected boxes predict SAME class (class_7: 35.85-35.89%)
✅ Variance across boxes: std < 0.02% for ALL classes (extremely low!)
✅ Score range: only 0.005-0.06% difference between different crops
✅ Model is deterministic but OVER-SMOOTHED - lacks discrimination

ROOT CAUSES (From optimized_training.py analysis):
==================================================

1. EXCESSIVE REGULARIZATION:
   - Dropout: 0.4, 0.4, 0.3 (3 dropout layers!)
   - L2 regularization: 0.01 on Dense layers
   - Label smoothing: 0.1 (10% uncertainty added to all labels)
   - AdamW weight_decay: 0.0001
   → Combined effect: Model converges to "safe" average predictions

2. STRONG AUGMENTATION:
   - rotation_range=30°
   - shift_range=0.2 (20%)
   - zoom_range=0.3 (30%)
   - shear_range=0.2
   - brightness_range=[0.7, 1.3]
   - channel_shift_range=30
   → May blur class boundaries too much for small dataset (610 images)

3. SMALL DATASET SIZE:
   - Total: 610 images across 9 classes
   - Per-class: 41-93 images only
   - Train split: ~488 images (80%)
   → Not enough diversity to learn discriminative features
   → With heavy regularization, model defaults to priors

4. CATEGORICAL CROSSENTROPY LOSS:
   - Treats all errors equally
   - With class_weights, focuses on recall but not precision
   - With label_smoothing, encourages uniform predictions
   → Hard-to-classify examples don't get extra focus

5. ARCHITECTURE:
   - EfficientNetV2B0 (frozen) → GAP → BatchNorm → Dropout(0.4) → Dense(512) + L2 
     → BatchNorm → Dropout(0.4) → Dense(256) + L2 → Dropout(0.3) → Dense(9)
   - Heavy regularization stack after frozen base
   → Bottleneck may be too constrained


EXPERIMENTAL TRAINING APPROACHES:
==================================

EXPERIMENT 1: Focal Loss + Reduced Regularization
--------------------------------------------------
**Target**: Force model to focus on hard examples and allow sharper decisions

Changes:
- Replace CategoricalCrossentropy with Focal Loss (alpha=0.25, gamma=2.0)
  * Focal loss: FL(pt) = -alpha * (1-pt)^gamma * log(pt)
  * Focuses training on hard-to-classify examples
  * Reduces loss contribution from easy examples

- Reduce label smoothing: 0.1 → 0.02 (2% instead of 10%)
  * Still prevents overconfidence but allows more peaked distributions

- Reduce dropout: [0.4, 0.4, 0.3] → [0.2, 0.2, 0.0]
  * Less aggressive regularization

- Reduce L2: 0.01 → 0.005
  * Lighter weight penalty

Implementation:
```python
import tensorflow as tf
from tensorflow import keras
import keras.backend as K

def focal_loss(alpha=0.25, gamma=2.0):
    def loss(y_true, y_pred):
        # Clip predictions
        y_pred = K.clip(y_pred, K.epsilon(), 1 - K.epsilon())
        
        # Calculate focal loss
        cross_entropy = -y_true * K.log(y_pred)
        weight = alpha * y_true * K.pow((1 - y_pred), gamma)
        loss = weight * cross_entropy
        
        return K.sum(loss, axis=-1)
    return loss

# In model compilation:
model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.00005),
    loss=focal_loss(alpha=0.25, gamma=2.0),
    metrics=['accuracy']
)
```

Expected Results:
- Higher variance in predictions (std > 0.5%)
- More confident predictions on clear examples
- Better discrimination between similar classes
- May sacrifice 1-2% validation accuracy for better real-world performance


EXPERIMENT 2: Temperature Scaling + Sharper Predictions
--------------------------------------------------------
**Target**: Post-train calibration to sharpen probability distributions

Changes:
- Train normally but save model before final softmax
- Add learnable temperature parameter T
- Calibrate on validation set: softmax(logits / T)
- T < 1.0 sharpens, T > 1.0 smooths

Implementation:
```python
# During inference (in models.py classify_image):
def classify_with_temperature(logits, temperature=0.5):
    """Apply temperature scaling to sharpen predictions."""
    scaled_logits = logits / temperature
    probs = np.exp(scaled_logits) / np.sum(np.exp(scaled_logits))
    return probs

# Calibrate temperature on validation set:
def find_optimal_temperature(model, val_data, temperatures=[0.3, 0.5, 0.7, 0.9]):
    best_t = 1.0
    best_variance = 0
    
    for t in temperatures:
        variances = []
        for batch in val_data:
            logits = model.predict(batch)
            for img_logits in logits:
                probs = classify_with_temperature(img_logits, t)
                variances.append(np.std(probs))
        
        avg_variance = np.mean(variances)
        if avg_variance > best_variance:
            best_variance = avg_variance
            best_t = t
    
    return best_t
```

Expected Results:
- Quick fix without retraining
- Temperature T=0.3-0.5 should increase variance to >1%
- More peaked distributions
- Lower entropy predictions


EXPERIMENT 3: Contrastive Learning (Advanced)
----------------------------------------------
**Target**: Learn discriminative embeddings that separate classes

Changes:
- Two-stage training:
  1. Supervised contrastive learning (SupCon loss)
  2. Linear classifier on frozen embeddings

- SupCon loss encourages:
  * Same-class samples → close embeddings
  * Different-class samples → far embeddings

Implementation:
```python
def supervised_contrastive_loss(features, labels, temperature=0.07):
    """
    features: (batch_size, embedding_dim)
    labels: (batch_size, num_classes) one-hot
    """
    batch_size = tf.shape(features)[0]
    
    # Normalize features
    features = tf.math.l2_normalize(features, axis=1)
    
    # Compute similarity matrix
    similarity_matrix = tf.matmul(features, features, transpose_b=True) / temperature
    
    # Mask for positive pairs (same class)
    labels = tf.argmax(labels, axis=1)
    labels = tf.expand_dims(labels, 0)
    mask = tf.equal(labels, tf.transpose(labels))
    mask = tf.cast(mask, tf.float32)
    
    # Remove diagonal
    logits_mask = tf.ones_like(mask) - tf.eye(batch_size)
    mask = mask * logits_mask
    
    # Compute loss
    exp_logits = tf.exp(similarity_matrix) * logits_mask
    log_prob = similarity_matrix - tf.math.log(tf.reduce_sum(exp_logits, axis=1, keepdims=True))
    
    mean_log_prob_pos = tf.reduce_sum(mask * log_prob, axis=1) / tf.reduce_sum(mask, axis=1)
    loss = -mean_log_prob_pos
    
    return tf.reduce_mean(loss)

# Stage 1: Train with SupCon
base_model = ... # EfficientNetV2B0
x = base_model.output
embedding = layers.Dense(128, name='embedding')(x)  # Projection head
model_stage1 = keras.Model(base_model.input, embedding)

model_stage1.compile(
    optimizer='adam',
    loss=supervised_contrastive_loss
)

# Stage 2: Freeze embeddings, train classifier
embedding_layer = model_stage1.get_layer('embedding')
embedding_layer.trainable = False
output = layers.Dense(num_classes, activation='softmax')(embedding_layer.output)
model_stage2 = keras.Model(model_stage1.input, output)
```

Expected Results:
- Much more discriminative features
- Clear separation between classes in embedding space
- Higher variance (std > 1%)
- May require more epochs to converge


EXPERIMENT 4: Ensemble with Augmentation Diversity
---------------------------------------------------
**Target**: Multiple models trained with different augmentation strategies

Changes:
- Train 3 models with different augmentation profiles:
  1. Light Aug: rotation=10, zoom=0.1, brightness=[0.9,1.1]
  2. Medium Aug: rotation=20, zoom=0.2, brightness=[0.8,1.2] (current)
  3. Heavy Aug: rotation=40, zoom=0.4, brightness=[0.6,1.4]

- At inference: average predictions from all 3 models

Implementation:
```python
# Train 3 models with different aug configs
models = []
for aug_strength in ['light', 'medium', 'heavy']:
    model = train_model(aug_config=aug_configs[aug_strength])
    models.append(model)

# Inference ensemble
def classify_ensemble(image, models):
    all_preds = []
    for model in models:
        preds = model.predict(image)
        all_preds.append(preds)
    
    # Average predictions
    avg_preds = np.mean(all_preds, axis=0)
    return avg_preds
```

Expected Results:
- More robust predictions
- Higher variance between different crops
- Better generalization
- 3x training time and inference cost


EXPERIMENT 5: Mixup + Reduced Smoothing
----------------------------------------
**Target**: Better generalization with synthetic data mixing

Changes:
- Remove spatial augmentation (rotation, zoom, shift)
- Add Mixup: mix pairs of images and labels
  * mixed_image = lambda * img1 + (1-lambda) * img2
  * mixed_label = lambda * label1 + (1-lambda) * label2

- Reduce label smoothing to 0.0 (Mixup provides similar effect)
- Reduce dropout to [0.2, 0.0, 0.0]

Implementation:
```python
def mixup_generator(generator, alpha=0.2):
    while True:
        # Get two batches
        X1, y1 = next(generator)
        X2, y2 = next(generator)
        
        # Sample mixing coefficient
        lam = np.random.beta(alpha, alpha, size=len(X1))
        lam = lam.reshape(-1, 1, 1, 1)
        
        # Mix images and labels
        X = lam * X1 + (1 - lam) * X2
        y = lam.reshape(-1, 1) * y1 + (1 - lam.reshape(-1, 1)) * y2
        
        yield X, y

# Wrap training generator
train_gen_mixed = mixup_generator(train_gen, alpha=0.2)
```

Expected Results:
- Smoother decision boundaries
- Better interpolation between classes
- May increase variance compared to current model
- Comparable accuracy to current approach


RECOMMENDED IMPLEMENTATION ORDER:
==================================

1. **START WITH: Experiment 1 (Focal Loss + Reduced Regularization)**
   - Most direct fix for current problem
   - Addresses root causes directly
   - Can be done quickly (~2 hours)
   - Expected: 3-5x variance increase

2. **IF NEEDED: Experiment 2 (Temperature Scaling)**
   - Can be added POST-TRAINING to Experiment 1 results
   - Zero training cost, just calibration
   - Quick validation if approach works

3. **IF TIME: Experiment 5 (Mixup)**
   - Good for small datasets
   - Complements focal loss well
   - ~2-3 hours additional training

4. **ADVANCED: Experiment 3 (Contrastive Learning)**
   - Most complex implementation
   - Highest potential for discrimination
   - Requires 2-stage training (~4-6 hours)
   - Try if Experiments 1-2-5 don't meet requirements


VALIDATION METRICS TO TRACK:
=============================

1. **Prediction Variance** (PRIMARY):
   - Current: std < 0.02%
   - Target: std > 0.5% for most classes
   - Measure on test_real_image.py script

2. **Prediction Entropy**:
   - Current: H ≈ 1.9 bits (very low for 9 classes)
   - Target: H > 2.5 bits
   - H = -sum(p * log2(p)) for prediction p

3. **Top-1 Diversity**:
   - Current: 1 unique prediction across 8 boxes
   - Target: >= 3-4 unique predictions

4. **Validation Accuracy**:
   - Current: 72.88%
   - Target: >= 68% (allow 5% drop for better variance)

5. **Per-Class Precision/Recall**:
   - Use confusion matrix to identify problematic classes
   - Check if variance increase affects specific classes more


IMPLEMENTATION PLAN:
=====================

File to Create: scripts/experimental_training.py
- Copy optimized_training.py as base
- Add --experiment flag: {focal, temperature, contrastive, ensemble, mixup}
- Implement focal loss function
- Reduce regularization parameters
- Add variance tracking during training
- Save experiment-specific models to training_outputs/classification_exp{N}/

Testing Protocol:
1. Train with Experiment 1 config
2. Run test_real_image.py to measure variance
3. Compare to baseline (current model)
4. If variance > 0.5%: deploy and test on real API
5. If variance still low: try Experiment 2 (temperature)
6. Iterate until targets met


ESTIMATED TIMELINE:
===================

Experiment 1 (Focal Loss):
- Implementation: 30 min
- Training: 1.5 hours (40 epochs)
- Validation: 15 min
- Total: ~2.5 hours

Experiment 2 (Temperature):
- Implementation: 15 min
- Calibration: 10 min
- Testing: 10 min
- Total: ~35 min

Experiments 3-5: 
- Each: 3-6 hours including implementation


NEXT STEPS:
===========

User decision needed:
A) Implement Experiment 1 now (Focal Loss + Reduced Reg)
B) Create experimental_training.py with all 5 experiments as options
C) Just implement quick temperature scaling on current model
D) Analyze current model confusion matrix first before deciding

"""
