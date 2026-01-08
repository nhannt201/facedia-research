"""
Model inference modules for FaceDia API.
Supports both detection (YOLO/ONNX) and classification (TFLite).
Optimized for CPU-only inference on Raspberry Pi 4.
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image
import io
import cv2

# Detection model (ONNX Runtime - CPU only)
_detection_session = None
_detection_input_name = None
_detection_input_shape = None
_detection_names = {}

# Classification model (TFLite)
_classification_interpreter = None
_classification_input_details = None
_classification_output_details = None
_classification_metadata = None


# =============================================================================
# DETECTION MODEL (YOLO/ONNX with ONNX Runtime - CPU only)
# =============================================================================

def load_detection_model(model_path: str) -> bool:
    """
    Load YOLO ONNX model using ONNX Runtime (CPU only).
    Returns True if successful.
    """
    global _detection_session, _detection_input_name, _detection_input_shape, _detection_names
    
    if not os.path.exists(model_path):
        print(f"[Detection] Model not found: {model_path}")
        return False
    
    try:
        import onnxruntime as ort
        
        # Force CPU-only execution
        print(f"[Detection] Loading ONNX model (CPU only): {model_path}")
        providers = ['CPUExecutionProvider']
        
        _detection_session = ort.InferenceSession(model_path, providers=providers)
        
        # Get input info
        input_info = _detection_session.get_inputs()[0]
        _detection_input_name = input_info.name
        _detection_input_shape = input_info.shape  # [batch, channels, height, width]
        
        # Default YOLO class names for acne detection (from your model training)
        # This should match what was used during training
        _detection_names = {0: "acne"}  # Single class for acne
        
        print(f"[Detection] Model loaded successfully.")
        print(f"[Detection] Input: {_detection_input_name}, Shape: {_detection_input_shape}")
        return True
        
    except Exception as e:
        print(f"[Detection] Failed to load model: {e}")
        _detection_session = None
        return False


def _preprocess_for_yolo(image: Image.Image, target_size: int = 640) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Preprocess image for YOLO inference.
    Returns: (preprocessed_image, scale_factor, original_size)
    """
    # Convert to RGB numpy array
    img = np.array(image.convert('RGB'))
    original_h, original_w = img.shape[:2]
    
    # Calculate scale to fit in target_size while maintaining aspect ratio
    scale = min(target_size / original_w, target_size / original_h)
    new_w = int(original_w * scale)
    new_h = int(original_h * scale)
    
    # Resize image
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Create padded image (letterbox)
    img_padded = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    pad_w = (target_size - new_w) // 2
    pad_h = (target_size - new_h) // 2
    img_padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = img_resized
    
    # Convert to CHW format and normalize
    img_input = img_padded.transpose(2, 0, 1).astype(np.float32) / 255.0
    img_input = np.expand_dims(img_input, axis=0)  # Add batch dimension
    
    return img_input, scale, (original_w, original_h), (pad_w, pad_h)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
    """Non-Maximum Suppression."""
    if len(boxes) == 0:
        return []
    
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    
    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        
        if len(order) == 1:
            break
        
        # Calculate IoU with remaining boxes
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        
        # Keep boxes with IoU less than threshold
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    
    return keep


def detect_boxes(
    image: Image.Image,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45
) -> List[Dict[str, Any]]:
    """
    Detect bounding boxes in image using YOLO ONNX model.
    Returns list of boxes with format: {label, confidence, bbox: [x1, y1, x2, y2]}
    """
    global _detection_session, _detection_input_name, _detection_input_shape, _detection_names
    
    if _detection_session is None:
        return []
    
    try:
        # Get target size from model input shape
        target_size = _detection_input_shape[2] if len(_detection_input_shape) >= 3 else 640
        if isinstance(target_size, str) or target_size <= 0:
            target_size = 640
        
        # Preprocess
        img_input, scale, (orig_w, orig_h), (pad_w, pad_h) = _preprocess_for_yolo(image, target_size)
        
        # Run inference
        outputs = _detection_session.run(None, {_detection_input_name: img_input})
        output = outputs[0]  # Shape: [1, num_classes+4, num_boxes] or [1, num_boxes, num_classes+4]
        
        # Handle different output formats
        if output.shape[1] < output.shape[2]:
            # Format: [1, 5+num_classes, num_boxes] -> transpose to [1, num_boxes, 5+num_classes]
            output = output.transpose(0, 2, 1)
        
        predictions = output[0]  # [num_boxes, 5+num_classes]
        
        # Parse predictions
        # YOLOv8 format: [x_center, y_center, width, height, class_scores...]
        boxes_raw = predictions[:, :4]
        class_scores = predictions[:, 4:]
        
        # Get best class and confidence for each box
        class_ids = np.argmax(class_scores, axis=1)
        confidences = np.max(class_scores, axis=1)
        
        # Filter by confidence
        mask = confidences >= conf_threshold
        boxes_raw = boxes_raw[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]
        
        if len(boxes_raw) == 0:
            return []
        
        # Convert from center format to corner format (x1, y1, x2, y2)
        boxes_xyxy = np.zeros_like(boxes_raw)
        boxes_xyxy[:, 0] = boxes_raw[:, 0] - boxes_raw[:, 2] / 2  # x1
        boxes_xyxy[:, 1] = boxes_raw[:, 1] - boxes_raw[:, 3] / 2  # y1
        boxes_xyxy[:, 2] = boxes_raw[:, 0] + boxes_raw[:, 2] / 2  # x2
        boxes_xyxy[:, 3] = boxes_raw[:, 1] + boxes_raw[:, 3] / 2  # y2
        
        # Remove padding and scale back to original size
        boxes_xyxy[:, 0] = (boxes_xyxy[:, 0] - pad_w) / scale
        boxes_xyxy[:, 1] = (boxes_xyxy[:, 1] - pad_h) / scale
        boxes_xyxy[:, 2] = (boxes_xyxy[:, 2] - pad_w) / scale
        boxes_xyxy[:, 3] = (boxes_xyxy[:, 3] - pad_h) / scale
        
        # Clip to image bounds
        boxes_xyxy[:, 0] = np.clip(boxes_xyxy[:, 0], 0, orig_w)
        boxes_xyxy[:, 1] = np.clip(boxes_xyxy[:, 1], 0, orig_h)
        boxes_xyxy[:, 2] = np.clip(boxes_xyxy[:, 2], 0, orig_w)
        boxes_xyxy[:, 3] = np.clip(boxes_xyxy[:, 3], 0, orig_h)
        
        # Apply NMS
        keep_indices = _nms(boxes_xyxy, confidences, iou_threshold)
        
        # Build results
        results = []
        for idx in keep_indices:
            cls_id = int(class_ids[idx])
            label = _detection_names.get(cls_id, str(cls_id))
            
            results.append({
                'label': label,
                'confidence': float(confidences[idx]),
                'bbox': [float(c) for c in boxes_xyxy[idx]]
            })
        
        return results
        
    except Exception as e:
        print(f"[Detection] Inference error: {e}")
        import traceback
        traceback.print_exc()
        return []


def is_detection_loaded() -> bool:
    """Check if detection model is loaded."""
    return _detection_session is not None


# =============================================================================
# CLASSIFICATION MODEL (TFLite)
# =============================================================================

def load_classification_model(model_path: str, metadata_path: str = None) -> bool:
    """
    Load classification TFLite model.
    Returns True if successful.
    """
    global _classification_interpreter, _classification_input_details
    global _classification_output_details, _classification_metadata
    
    if not os.path.exists(model_path):
        print(f"[Classification] Model not found: {model_path}")
        return False
    
    try:
        # Try tflite_runtime first (optimized for ARM)
        try:
            import tflite_runtime.interpreter as tflite
            print("[Classification] Using tflite_runtime")
        except ImportError:
            import tensorflow.lite as tflite
            print("[Classification] Using tensorflow.lite")
        
        print(f"[Classification] Loading model: {model_path}")
        _classification_interpreter = tflite.Interpreter(model_path=model_path)
        _classification_interpreter.allocate_tensors()
        
        _classification_input_details = _classification_interpreter.get_input_details()
        _classification_output_details = _classification_interpreter.get_output_details()
        
        # Load metadata
        if metadata_path and os.path.exists(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                _classification_metadata = json.load(f)
            print(f"[Classification] Loaded metadata with {len(_classification_metadata.get('class_names', []))} classes")
        else:
            _classification_metadata = None
        
        print(f"[Classification] Model loaded successfully")
        return True
        
    except Exception as e:
        print(f"[Classification] Failed to load model: {e}")
        _classification_interpreter = None
        return False


def classify_image(
    image: Image.Image,
    min_score: float = 0.05,
    exclude_classes: List[str] = None
) -> List[Dict[str, Any]]:
    """
    Classify image.
    Returns list of predictions with format: {type, label, percent}
    """
    global _classification_interpreter, _classification_input_details
    global _classification_output_details, _classification_metadata
    
    if _classification_interpreter is None:
        return []
    
    exclude_classes = exclude_classes or []
    
    try:
        # Get input shape
        input_shape = _classification_input_details[0]['shape']
        height, width = input_shape[1], input_shape[2]
        
        # Preprocess image
        img = image.convert('RGB')
        img = img.resize((width, height))
        
        # ResNet preprocessing: mean-centered normalization
        # Same as tf.keras.applications.resnet.preprocess_input
        img_array = np.array(img, dtype=np.float32)
        # Mean values for ImageNet [R, G, B]
        img_array[..., 0] -= 103.939
        img_array[..., 1] -= 116.779
        img_array[..., 2] -= 123.68
        img_array = np.expand_dims(img_array, axis=0)
        
        # Run inference
        _classification_interpreter.set_tensor(
            _classification_input_details[0]['index'],
            img_array
        )
        _classification_interpreter.invoke()
        
        output = _classification_interpreter.get_tensor(
            _classification_output_details[0]['index']
        )[0]
        
        # Get class names and labels
        if _classification_metadata:
            class_names = _classification_metadata.get('class_names', [])
            class_labels = _classification_metadata.get('class_labels', {})
        else:
            class_names = [f"class_{i}" for i in range(len(output))]
            class_labels = {}
        
        # Build results
        results = []
        for i, score in enumerate(output):
            if i < len(class_names):
                class_name = class_names[i]
            else:
                class_name = f"class_{i}"
            
            # Skip excluded classes
            if class_name in exclude_classes:
                continue
            
            # Skip low scores
            if score < min_score:
                continue
            
            results.append({
                'type': class_name.lower(),
                'label': class_labels.get(class_name, class_name),
                'percent': float(score)
            })
        
        # Sort by score descending
        results.sort(key=lambda x: x['percent'], reverse=True)
        
        return results
        
    except Exception as e:
        print(f"[Classification] Inference error: {e}")
        return []


def classify_bytes(
    image_bytes: bytes,
    min_score: float = 0.05,
    exclude_classes: List[str] = None
) -> List[Dict[str, Any]]:
    """Classify image from bytes."""
    img = Image.open(io.BytesIO(image_bytes))
    return classify_image(img, min_score, exclude_classes)


def is_classification_loaded() -> bool:
    """Check if classification model is loaded."""
    return _classification_interpreter is not None


def get_classification_classes() -> List[str]:
    """Get list of classification class names."""
    if _classification_metadata:
        return _classification_metadata.get('class_names', [])
    return []


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def crop_image(image: Image.Image, bbox: List[float]) -> Image.Image:
    """
    Crop image by bounding box.
    bbox format: [x1, y1, x2, y2]

    If the app config requests context padding, use `crop_with_context` to expand
    the bbox by the configured padding_factor.
    """
    x1, y1, x2, y2 = bbox
    
    # Ensure valid coordinates
    width, height = image.size
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))

    # Use context padding if configured
    try:
        from app.config import get_config
        cfg = get_config()
        if getattr(cfg.classification, 'use_context_padding', False):
            from app.crop_with_context import crop_with_context
            return crop_with_context(image, [x1, y1, x2, y2], padding_factor=cfg.classification.padding_factor)
    except Exception:
        # If something goes wrong, fall back to default crop
        pass
    
    return image.crop((int(x1), int(y1), int(x2), int(y2)))


def image_to_bytes(image: Image.Image, format: str = "PNG") -> bytes:
    """Convert PIL Image to bytes."""
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return buffer.getvalue()


# =============================================================================
# WARMUP
# =============================================================================

def warmup_models(sample_image_path: str = None):
    """
    Warm up models with a sample image.
    This loads the models into memory for faster first inference.
    """
    print("[Warmup] Starting model warmup...")
    
    # Create a small test image if no sample provided
    if sample_image_path and os.path.exists(sample_image_path):
        img = Image.open(sample_image_path)
    else:
        img = Image.new('RGB', (224, 224), color='white')
    
    # Warmup detection
    if is_detection_loaded():
        try:
            detect_boxes(img, conf_threshold=0.5)
            print("[Warmup] Detection model warmed up")
        except Exception as e:
            print(f"[Warmup] Detection warmup failed: {e}")
    
    # Warmup classification
    if is_classification_loaded():
        try:
            classify_image(img, min_score=0.5)
            print("[Warmup] Classification model warmed up")
        except Exception as e:
            print(f"[Warmup] Classification warmup failed: {e}")
    
    print("[Warmup] Complete")
