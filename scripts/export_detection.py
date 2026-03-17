#!/usr/bin/env python3
"""Export detection model to ONNX for mobile deployment."""
import argparse
import os
import shutil
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', default='training_outputs/detection_v2/weights/best.pt')
    parser.add_argument('--imgsz', type=int, default=896)
    parser.add_argument('--output', default='training_outputs/detection_v2/model.onnx')
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--data', default='dataset_optimized/data.yaml')
    args = parser.parse_args()

    print(f"Loading model: {args.weights}")
    model = YOLO(args.weights)

    # Validate before export
    if args.validate:
        print(f"\n--- Validation at {args.imgsz}x{args.imgsz} ---")
        metrics = model.val(data=args.data, imgsz=args.imgsz, batch=4)
        print(f"  mAP50: {metrics.box.map50:.4f}")
        print(f"  mAP50-95: {metrics.box.map:.4f}")
        print(f"  Precision: {metrics.box.mp:.4f}")
        print(f"  Recall: {metrics.box.mr:.4f}")

    # Export to ONNX
    print(f"\n--- Exporting to ONNX ({args.imgsz}x{args.imgsz}) ---")
    model.export(
        format='onnx',
        imgsz=args.imgsz,
        simplify=True,
        opset=12,
        dynamic=False,
    )

    onnx_path = args.weights.replace('.pt', '.onnx')
    if os.path.exists(onnx_path):
        shutil.copy2(onnx_path, args.output)
        size_mb = os.path.getsize(args.output) / 1024 / 1024
        print(f"  ONNX exported: {args.output} ({size_mb:.1f} MB)")
    else:
        print(f"  ERROR: Expected ONNX at {onnx_path} not found")


if __name__ == '__main__':
    main()
