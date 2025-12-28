# ONNX -> TFLite Conversion (for Raspberry Pi)

This document explains how to convert the ONNX model shipped at `docker/api/model/model.onnx` into a Pi-friendly TFLite model (default: float16 quantization).

## Options

- Float16 (recommended for Raspberry Pi 4): smaller model and faster inference than float32; no calibration dataset required.
- INT8: smallest/fastest but requires a representative calibration dataset (images) for quantization.

## Requirements

- A host that can install `tensorflow` (Recommended <= 2.19.0) and `onnx2tf`.
- Python environment (virtualenv/venv) with sufficient disk space.

Example packages:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "tensorflow<=2.19.0" onnx2tf numpy pillow
```

Note: Installing `tensorflow` on some CI or constrained hosts fails; if that happens, perform conversion on a different machine (desktop or cloud VM) that supports the TensorFlow wheel.

## Conversion script

A helper script exists at `docker/api/scripts/convert_onnx_to_tflite.py`.

Usage (float16):

```bash
python docker/api/scripts/convert_onnx_to_tflite.py --onnx docker/api/model/model.onnx --out docker/api/model --quantize float16
```

Usage (int8, requires calibration images folder):

```bash
python docker/api/scripts/convert_onnx_to_tflite.py --onnx docker/api/model/model.onnx --out docker/api/model --quantize int8 --calib_images /path/to/calib_images
```

Output files (written under `docker/api/model/`):

- `model_float16.tflite` (float16 quantized)
- `model_int8.tflite` (if int8 quantization was performed)
- `model.tflite` (no quantization)

## Running the conversion inside the API

If you want to trigger conversion via the running demo API (local only), call the endpoint:

POST /api/convert_onnx?quantize=float16

This will run the script on the host running the API (again, TF and onnx2tf must be installed on that host).

## Alternatives

- Convert on a machine that already has TensorFlow installed and copy the final `.tflite` into `docker/api/model/`.
- Use cloud or desktop environments for conversion, then copy artifacts into the repo for Pi deployment.

## Notes for Raspberry Pi

- On the Pi, prefer `tflite-runtime` (smaller) instead of full TensorFlow. Use `tflite-runtime` only for inference, not conversion.
- For best performance consider enabling NEON/VM feature flags and use appropriate `tflite-runtime` wheel for your OS/arch.
