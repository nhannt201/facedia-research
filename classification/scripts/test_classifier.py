#!/usr/bin/env python3
"""
Test inference script cho classification model.
"""

import os
import sys
import argparse
import json
from pathlib import Path
from PIL import Image
import numpy as np

try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    import tensorflow.lite as tflite


def load_model(model_path: str, metadata_path: str = None):
    """Load TFLite model và metadata."""
    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Load metadata if available
    metadata = None
    if metadata_path and os.path.exists(metadata_path):
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
    
    return interpreter, input_details, output_details, metadata


def preprocess_image(image_path: str, input_shape: tuple) -> np.ndarray:
    """Preprocess ảnh cho inference."""
    img = Image.open(image_path).convert('RGB')
    img = img.resize((input_shape[1], input_shape[2]))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def predict(interpreter, input_details, output_details, image_array: np.ndarray) -> np.ndarray:
    """Run inference."""
    interpreter.set_tensor(input_details[0]['index'], image_array)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    return output[0]


def main():
    parser = argparse.ArgumentParser(description="Test classification model")
    parser.add_argument("image", type=str, help="Path to image file")
    parser.add_argument("--model", "-m", type=str, required=True, help="Path to TFLite model")
    parser.add_argument("--metadata", type=str, default=None, help="Path to metadata JSON")
    parser.add_argument("--top-k", "-k", type=int, default=3, help="Top K results")
    
    args = parser.parse_args()
    
    # Load model
    print(f"Loading model: {args.model}")
    interpreter, input_details, output_details, metadata = load_model(
        args.model, args.metadata
    )
    
    input_shape = input_details[0]['shape']
    print(f"Input shape: {input_shape}")
    
    # Get class names
    if metadata and 'class_names' in metadata:
        class_names = metadata['class_names']
        class_labels = metadata.get('class_labels', {})
    else:
        class_names = [f"class_{i}" for i in range(output_details[0]['shape'][1])]
        class_labels = {}
    
    # Preprocess image
    print(f"Processing image: {args.image}")
    img_array = preprocess_image(args.image, input_shape)
    
    # Run inference
    predictions = predict(interpreter, input_details, output_details, img_array)
    
    # Get top K results
    top_indices = np.argsort(predictions)[::-1][:args.top_k]
    
    print(f"\nTop {args.top_k} predictions:")
    print("-" * 50)
    
    for idx in top_indices:
        class_name = class_names[idx]
        label = class_labels.get(class_name, class_name)
        score = predictions[idx]
        print(f"  {class_name}: {score*100:.2f}% ({label})")


if __name__ == "__main__":
    main()
