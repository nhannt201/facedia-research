# Model artifacts (demo API)

This repository includes an ONNX export of the trained YOLO model used by the demo API.

- ONNX model (used for ONNX Runtime/ultralytics fallback): `docker/api/model/model.onnx`
- Expected TFLite outputs (when conversion completes):
  - `docker/api/model/model_float16.tflite` (float16 quantized for Raspberry Pi)
  - `docker/api/model/model_int8.tflite` (optional int8 calibration)

How to run inference locally

- Use the demo API endpoints:
  - `POST /api/predict?conf=<float>&debug=true` — run ad-hoc inference on an image and get diagnostics
  - `POST /api/upload?conf=<float>&debug=true` — upload image and return detections

- Quick local test script (falls back to TestClient when server is not running):
  - `docker/api/scripts/test_predict_api.py --image <path> --endpoint predict --conf 0.01 --debug`

Notes

- If `onnxruntime-gpu` is not available, the API will use CPU ONNX Runtime (works but slower).
- TFLite conversion is handled by `docker/api/scripts/convert_onnx_to_tflite.py` (requires a TF-capable host).
