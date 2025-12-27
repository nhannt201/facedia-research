#!/usr/bin/env python3
"""Simple inference example using ultralytics to run a TFLite model (or other exported formats).

Usage:
  python infer_with_ultralytics.py --model model.tflite --image test.jpg --conf 0.25

Note: This requires the `ultralytics` package in your environment. On a Raspberry Pi, if you have the tflite model and tflite runtime, you can also use `ultralytics` if available.
"""

import argparse
from ultralytics import YOLO
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--image', required=True)
p.add_argument('--conf', type=float, default=0.25)
args = p.parse_args()

model = YOLO(args.model)
results = model.predict(source=args.image, conf=args.conf, imgsz=640)

# Show basic results
for r in results:
    print('Image:', r.path)
    print('Boxes:', r.boxes.xyxy.tolist() if hasattr(r.boxes, 'xyxy') else r.boxes)
    print('Scores:', r.boxes.conf.tolist() if hasattr(r.boxes, 'conf') else None)
    print('Classes:', r.boxes.cls.tolist() if hasattr(r.boxes, 'cls') else None)
    # Save annotated image next to input
    out = Path(r.path).with_name(Path(r.path).stem + '_pred.jpg')
    r.plot().save(out)
    print('Saved annotated result to', out)
