#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./export_to_tflite.sh path/to/best.pt --quantize int8

if [ ! -f ".venv/bin/activate" ]; then
  echo "Virtual environment not found. Run scripts/setup_env.sh first." >&2
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if [ $# -lt 1 ]; then
  echo "Usage: $0 path/to/model.pt [--quantize int8|float16]" >&2
  exit 1
fi
MODEL_PT=$1
shift

# Use the ultralytics export command
# Supported formats include: onnx, torchscript, engine, coreml, tflite, saved_model
# Quantization options are handled by Ultralytics where available.
if [ $# -gt 0 ]; then
  yolo export model="$MODEL_PT" format=tflite "$@"
else
  yolo export model="$MODEL_PT" format=tflite
fi

echo "Export completed. Find exported files in the same directory as the input model or 'export' folder shown by Ultralytics." 
