#!/usr/bin/env python3
"""
Auto Label Script for FaceDia
Uses trained YOLO model to auto-label images and export to Label Studio format.

Usage:
    python auto_label.py --input /mnt/e/path/to/images --output /mnt/e/path/to/output --conf 0.3

Output:
    - Copies images to output folder
    - Creates Label Studio JSON import file
    - Creates preview images with bounding boxes (optional)
"""

import os
import sys
import json
import argparse
import shutil
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
import uuid

# Project paths
PROJECT_DIR = Path('/home/nhan/facedia-research')
DEFAULT_MODEL = PROJECT_DIR / 'api' / 'models' / 'detection' / 'model.onnx'
TRAINING_MODEL = PROJECT_DIR / 'training_outputs' / 'detection' / 'weights' / 'best.pt'


def load_model(model_path: Path = None):
    """Load YOLO model for inference"""
    from ultralytics import YOLO
    
    # Try training model first, then API model
    if model_path and Path(model_path).exists():
        return YOLO(str(model_path))
    
    if TRAINING_MODEL.exists():
        print(f"Using training model: {TRAINING_MODEL}")
        return YOLO(str(TRAINING_MODEL))
    
    if DEFAULT_MODEL.exists():
        print(f"Using API model: {DEFAULT_MODEL}")
        return YOLO(str(DEFAULT_MODEL))
    
    raise FileNotFoundError("No model found! Train a model first.")


def predict_image(model, image_path: Path, conf_threshold: float = 0.25, img_size: int = 960):
    """Run inference on a single image"""
    results = model.predict(
        source=str(image_path),
        conf=conf_threshold,
        imgsz=img_size,
        verbose=False
    )
    
    if not results:
        return []
    
    result = results[0]
    detections = []
    
    if result.boxes is not None:
        boxes = result.boxes
        for i in range(len(boxes)):
            box = boxes[i]
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            cls_name = result.names[cls]
            
            detections.append({
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'confidence': conf,
                'class_id': cls,
                'class_name': cls_name
            })
    
    return detections


def convert_to_label_studio(image_path: Path, detections: List[Dict], 
                            img_width: int, img_height: int,
                            image_url: str = None) -> Dict:
    """
    Convert detections to Label Studio JSON format.
    
    Label Studio format:
    {
        "data": {"image": "url_or_path"},
        "predictions": [{
            "result": [{
                "type": "rectanglelabels",
                "value": {
                    "x": percent, "y": percent,
                    "width": percent, "height": percent,
                    "rectanglelabels": ["class_name"]
                }
            }]
        }]
    }
    """
    # Generate unique IDs
    task_id = str(uuid.uuid4())[:8]
    
    # Image URL (relative path for Label Studio local storage)
    if image_url is None:
        image_url = f"/data/local-files/?d={image_path.name}"
    
    # Convert detections to Label Studio format
    annotations = []
    for det in detections:
        # Convert to percentage
        x_pct = (det['x1'] / img_width) * 100
        y_pct = (det['y1'] / img_height) * 100
        w_pct = ((det['x2'] - det['x1']) / img_width) * 100
        h_pct = ((det['y2'] - det['y1']) / img_height) * 100
        
        annotation = {
            "id": str(uuid.uuid4())[:8],
            "type": "rectanglelabels",
            "from_name": "label",
            "to_name": "image",
            "original_width": img_width,
            "original_height": img_height,
            "value": {
                "x": x_pct,
                "y": y_pct,
                "width": w_pct,
                "height": h_pct,
                "rotation": 0,
                "rectanglelabels": [det['class_name']]
            },
            "score": det['confidence']
        }
        annotations.append(annotation)
    
    task = {
        "id": task_id,
        "data": {
            "image": image_url
        },
        "predictions": [{
            "model_version": "yolov8_acne",
            "score": sum(d['confidence'] for d in detections) / len(detections) if detections else 0,
            "result": annotations
        }] if annotations else []
    }
    
    return task


def draw_boxes_on_image(image_path: Path, detections: List[Dict], output_path: Path):
    """Draw bounding boxes on image and save"""
    from PIL import Image, ImageDraw, ImageFont
    
    img = Image.open(image_path)
    draw = ImageDraw.Draw(img)
    
    # Try to load a font, fallback to default
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except:
        font = ImageFont.load_default()
    
    for det in detections:
        x1, y1, x2, y2 = det['x1'], det['y1'], det['x2'], det['y2']
        conf = det['confidence']
        cls_name = det['class_name']
        
        # Draw box
        color = (255, 0, 0)  # Red
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        
        # Draw label
        label = f"{cls_name} {conf:.2f}"
        bbox = draw.textbbox((x1, y1 - 20), label, font=font)
        draw.rectangle(bbox, fill=color)
        draw.text((x1, y1 - 20), label, fill=(255, 255, 255), font=font)
    
    img.save(output_path)
    return img.size


def process_folder(
    input_dir: Path,
    output_dir: Path,
    model_path: Path = None,
    conf_threshold: float = 0.25,
    img_size: int = 960,
    save_preview: bool = True,
    recursive: bool = False
):
    """
    Process all images in a folder and create Label Studio export.
    """
    from PIL import Image
    
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    
    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / 'images'
    images_dir.mkdir(exist_ok=True)
    
    if save_preview:
        preview_dir = output_dir / 'previews'
        preview_dir.mkdir(exist_ok=True)
    
    # Load model
    print("Loading model...")
    model = load_model(model_path)
    
    # Find all images
    patterns = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_files = []
    
    if recursive:
        for pattern in patterns:
            image_files.extend(input_dir.rglob(pattern))
    else:
        for pattern in patterns:
            image_files.extend(input_dir.glob(pattern))
    
    image_files = sorted(set(image_files))
    print(f"Found {len(image_files)} images")
    
    # Process images
    label_studio_tasks = []
    stats = {
        'total_images': len(image_files),
        'images_with_detections': 0,
        'total_detections': 0
    }
    
    for i, img_path in enumerate(image_files):
        if (i + 1) % 100 == 0:
            print(f"Processing {i + 1}/{len(image_files)}...")
        
        try:
            # Get image size
            with Image.open(img_path) as img:
                img_width, img_height = img.size
            
            # Run detection
            detections = predict_image(model, img_path, conf_threshold, img_size)
            
            if detections:
                stats['images_with_detections'] += 1
                stats['total_detections'] += len(detections)
            
            # Copy image to output
            output_img_path = images_dir / img_path.name
            shutil.copy2(img_path, output_img_path)
            
            # Create Label Studio task
            # Use relative path for local storage
            image_url = f"/data/local-files/?d=images/{img_path.name}"
            task = convert_to_label_studio(
                img_path, detections, img_width, img_height, image_url
            )
            label_studio_tasks.append(task)
            
            # Save preview with boxes
            if save_preview and detections:
                preview_path = preview_dir / f"preview_{img_path.name}"
                draw_boxes_on_image(img_path, detections, preview_path)
        
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    # Save Label Studio JSON
    ls_json_path = output_dir / 'label_studio_import.json'
    with open(ls_json_path, 'w', encoding='utf-8') as f:
        json.dump(label_studio_tasks, f, indent=2, ensure_ascii=False)
    
    # Also save a simpler format (just detections per image)
    simple_json_path = output_dir / 'detections.json'
    simple_data = {}
    for task in label_studio_tasks:
        img_name = task['data']['image'].split('/')[-1]
        if task['predictions'] and task['predictions'][0]['result']:
            simple_data[img_name] = {
                'boxes': [
                    {
                        'x': r['value']['x'],
                        'y': r['value']['y'],
                        'width': r['value']['width'],
                        'height': r['value']['height'],
                        'label': r['value']['rectanglelabels'][0],
                        'confidence': r.get('score', 0)
                    }
                    for r in task['predictions'][0]['result']
                ]
            }
    
    with open(simple_json_path, 'w', encoding='utf-8') as f:
        json.dump(simple_data, f, indent=2, ensure_ascii=False)
    
    # Save stats
    stats_path = output_dir / 'stats.json'
    stats['output_dir'] = str(output_dir)
    stats['model'] = str(model_path or TRAINING_MODEL)
    stats['conf_threshold'] = conf_threshold
    stats['timestamp'] = datetime.now().isoformat()
    
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 60)
    print("AUTO LABELING COMPLETE")
    print("=" * 60)
    print(f"Total images processed: {stats['total_images']}")
    print(f"Images with detections: {stats['images_with_detections']}")
    print(f"Total detections: {stats['total_detections']}")
    print(f"\nOutput files:")
    print(f"  Images: {images_dir}")
    print(f"  Label Studio JSON: {ls_json_path}")
    print(f"  Simple detections: {simple_json_path}")
    if save_preview:
        print(f"  Previews: {preview_dir}")
    print("\nTo import to Label Studio:")
    print("  1. Create a new project in Label Studio")
    print("  2. Go to Settings > Cloud Storage > Add Source Storage")
    print("  3. Select 'Local files' and point to the images folder")
    print(f"  4. Import {ls_json_path}")
    
    return stats


def main():
    parser = argparse.ArgumentParser(description='Auto-label images using trained YOLO model')
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='Input folder with images')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='Output folder for labeled data')
    parser.add_argument('--model', '-m', type=str, default=None,
                        help='Path to YOLO model (default: use best trained model)')
    parser.add_argument('--conf', '-c', type=float, default=0.25,
                        help='Confidence threshold (default: 0.25)')
    parser.add_argument('--imgsz', type=int, default=960,
                        help='Image size for inference (default: 960)')
    parser.add_argument('--no-preview', action='store_true',
                        help='Skip generating preview images')
    parser.add_argument('--recursive', '-r', action='store_true',
                        help='Search images recursively')
    
    args = parser.parse_args()
    
    process_folder(
        input_dir=Path(args.input),
        output_dir=Path(args.output),
        model_path=Path(args.model) if args.model else None,
        conf_threshold=args.conf,
        img_size=args.imgsz,
        save_preview=not args.no_preview,
        recursive=args.recursive
    )


if __name__ == '__main__':
    main()
