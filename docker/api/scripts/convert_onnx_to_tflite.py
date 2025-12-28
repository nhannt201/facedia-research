#!/usr/bin/env python3
"""Convert ONNX -> TensorFlow SavedModel -> TFLite (float16 or int8).

Usage:
  python convert_onnx_to_tflite.py --onnx docker/api/model/model.onnx --out docker/api/model --quantize float16

Notes:
- Requires `onnx2tf` and `tensorflow` to be installed in the environment where this runs.
- For INT8 quantization you need calibration images; the script will accept a folder of sample images (BHWC uint8) or will attempt to use a small sample if available.
- Run on a machine with network access (not all packages install cleanly on embedded devices).
"""
from pathlib import Path
import argparse
import sys
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--onnx', required=True)
    p.add_argument('--out', default='docker/api/model')
    p.add_argument('--quantize', choices=['float16','int8','none'], default='float16')
    p.add_argument('--calib_images', default=None, help='Optional folder with representative images for INT8 calibration')
    args = p.parse_args()

    onnx_file = Path(args.onnx)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not onnx_file.exists():
        print('ONNX file not found:', onnx_file)
        sys.exit(2)

    try:
        import onnx2tf
    except Exception as e:
        print('onnx2tf not installed. Install with: pip install onnx2tf')
        sys.exit(1)
    try:
        from ultralytics.utils.export import onnx2saved_model
    except Exception:
        print('ultralytics utilities not available; falling back to direct onnx2tf.convert usage')
        onnx2saved_model = None

    int8 = args.quantize == 'int8'

    print('Starting conversion ONNX -> SavedModel (this may take a while)')
    # onnx2tf.convert wrapper will create a saved_model directory
    saved_model_dir = out_dir / 'saved_model'
    saved_model_dir.mkdir(parents=True, exist_ok=True)

    # Try ultralytics helper if available
    if onnx2saved_model is not None:
        try:
            onnx2saved_model(str(onnx_file), saved_model_dir, int8=int8, images=None)
            print('SavedModel created at', saved_model_dir)
        except Exception as e:
            print('ultralytics onnx2saved_model failed:', e)
            print('Attempting direct onnx2tf.convert...')
            onnx2tf.convert(input_onnx_file_path=str(onnx_file), output_folder_path=str(saved_model_dir))
    else:
        onnx2tf.convert(input_onnx_file_path=str(onnx_file), output_folder_path=str(saved_model_dir))

    # Convert SavedModel to TFLite
    print('Converting SavedModel to TFLite...')
    try:
        import tensorflow as tf
    except Exception:
        print('TensorFlow not installed. Install with: pip install "tensorflow<=2.19.0"')
        sys.exit(1)

    # Load saved model
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    if args.quantize == 'float16':
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_model = converter.convert()
        out_file = out_dir / 'model_float16.tflite'
        out_file.write_bytes(tflite_model)
        print('Wrote', out_file)
    elif args.quantize == 'int8':
        # INT8 requires representative dataset
        if args.calib_images is None:
            print('INT8 requested but no calibration images. Provide --calib_images folder.')
            sys.exit(1)
        # implement representative dataset generator
        import glob
        from PIL import Image
        files = glob.glob(str(Path(args.calib_images) / '*'))
        def representative_gen():
            for f in files:
                img = Image.open(f).convert('RGB')
                img = img.resize((128,128))
                arr = np.array(img).astype(np.float32)
                arr = np.expand_dims(arr, 0)
                yield [arr]
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_gen
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.uint8
        converter.inference_output_type = tf.uint8
        tflite_model = converter.convert()
        out_file = out_dir / 'model_int8.tflite'
        out_file.write_bytes(tflite_model)
        print('Wrote', out_file)
    else:
        tflite_model = converter.convert()
        out_file = out_dir / 'model.tflite'
        out_file.write_bytes(tflite_model)
        print('Wrote', out_file)

if __name__ == '__main__':
    main()
