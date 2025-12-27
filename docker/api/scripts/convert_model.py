#!/usr/bin/env python3
"""Helper script to convert a trained Ultralytics YOLO model to TFLite suitable for Raspberry Pi.

Usage:
  python convert_model.py --model path/to/model.pt --out outdir --format tflite --quantize float16

Note: this requires `ultralytics` and `tensorflow` (or `tflite_runtime` depending on the target). If those are not installed, the script will print instructions.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path


def export_with_ultralytics(model_path, out_dir, fmt='tflite', quantize=None):
    cmd = [sys.executable, '-m', 'ultralytics', 'export', f'model={model_path}', f'format={fmt}']
    if quantize:
        cmd.append(f'--quantize={quantize}')
    print('Running:', ' '.join(cmd))
    rc = subprocess.call(cmd)
    return rc == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--out', default='export')
    p.add_argument('--format', default='tflite')
    p.add_argument('--quantize', default='float16', help='float16 or int8')
    args = p.parse_args()

    model = Path(args.model)
    if not model.exists():
        print('Model not found:', args.model)
        sys.exit(2)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Attempt ultralytics export
    ok = export_with_ultralytics(str(model), str(out_dir), fmt=args.format, quantize=args.quantize)
    if ok:
        print('Export succeeded. Check folder:', out_dir)
    else:
        print('Export failed. Make sure ultralytics and tensorflow are installed in the environment.')


if __name__ == '__main__':
    main()
