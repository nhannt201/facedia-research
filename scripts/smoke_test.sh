#!/usr/bin/env bash
set -euo pipefail

# scripts/smoke_test.sh
# Usage:
#   ./scripts/smoke_test.sh --dataset dataset --epochs 1 --img 640 --batch 16 --device 0
# Performs: verify dataset -> 1-epoch train -> inference on a sample image -> prints GPU summary

DATASET=dataset
EPOCHS=1
IMG=640
BATCH=16
DEVICE=0
MODEL=yolov8n.pt
SAMPLE_IMAGE=""

REPAIR=1
while [ "$#" -gt 0 ]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --img) IMG="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --sample-image) SAMPLE_IMAGE="$2"; shift 2 ;;
    --no-repair) REPAIR=0; shift ;;
    -h|--help) echo "Usage: $0 [--dataset DIR] [--epochs N] [--img SIZE] [--batch N] [--device ID] [--model MODEL] [--no-repair]"; exit 0 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done

echo "Smoke test starting: dataset=$DATASET epochs=$EPOCHS img=$IMG batch=$BATCH device=$DEVICE model=$MODEL"

# Ensure venv present and activate
if [ ! -f .venv/bin/activate ]; then
  echo "Virtualenv not found. Run ./scripts/setup_env.sh --apt-install first." >&2
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

# Basic checks
if [ ! -d "$DATASET" ]; then
  echo "Dataset directory not found: $DATASET" >&2
  exit 1
fi
if [ ! -f "$DATASET/data.yaml" ]; then
  echo "data.yaml not found in $DATASET; ensure convert_vott_to_yolo created it." >&2
  exit 1
fi

echo "Dataset overview:"
echo "  images/train: $(ls -1 $DATASET/images/train | wc -l)"
echo "  images/val:   $(ls -1 $DATASET/images/val | wc -l)"
echo "  labels/train: $(ls -1 $DATASET/labels/train | wc -l)"

# optionally run repair before training
if [ "$REPAIR" -eq 1 ]; then
  echo "Running image repair (Pillow + jpegtran fallback) on dataset..."
  if [ -x scripts/repair_images.sh ]; then
    ./scripts/repair_images.sh --dataset "$DATASET" --fix --jpegtran || true
  else
    echo "repair script not executable or not found; run: chmod +x scripts/repair_images.sh" >&2
  fi
  if [ -f "$DATASET/repair_report.txt" ]; then
    echo "Repair summary:"; tail -n +1 "$DATASET/repair_report.txt" | sed -n '1,6p'
  fi
fi

# pick sample image if none provided
if [ -z "$SAMPLE_IMAGE" ]; then
  if ls "$DATASET/images/val" >/dev/null 2>&1; then
    SAMPLE_IMAGE=$(ls "$DATASET/images/val" | head -n1)
    SAMPLE_IMAGE="$DATASET/images/val/$SAMPLE_IMAGE"
  else
    SAMPLE_IMAGE=$(ls "$DATASET/images/train" | head -n1)
    SAMPLE_IMAGE="$DATASET/images/train/$SAMPLE_IMAGE"
  fi
fi

echo "Using sample image: $SAMPLE_IMAGE"

# Pre-train GPU check
echo "GPU status (before train):"
nvidia-smi || true

# Run a short training
echo "Starting quick train (this may take a few minutes)."
# Use the ultralytics yolo CLI
yolo train data="$DATASET/data.yaml" model="$MODEL" epochs=$EPOCHS imgsz=$IMG batch=$BATCH device=$DEVICE

# Find the latest run output
RUN_DIR=$(ls -td runs/train/* 2>/dev/null | head -n1 || true)
if [ -z "$RUN_DIR" ]; then
  echo "No training run found in runs/train; check logs." >&2
  exit 1
fi
WEIGHT_PATH="$RUN_DIR/weights/best.pt"
if [ ! -f "$WEIGHT_PATH" ]; then
  WEIGHT_PATH="$RUN_DIR/weights/last.pt"
fi

if [ ! -f "$WEIGHT_PATH" ]; then
  echo "No weights found at $WEIGHT_PATH" >&2
  exit 1
fi

echo "Running inference with: $WEIGHT_PATH on $SAMPLE_IMAGE"
python scripts/infer_with_ultralytics.py --model "$WEIGHT_PATH" --image "$SAMPLE_IMAGE" --conf 0.25 || true

# Post-train GPU check
echo "GPU status (after train):"
nvidia-smi || true

echo "Smoke test complete. Check:"
echo "  Training run: $RUN_DIR"
echo "  Output images: ${SAMPLE_IMAGE%.*}_pred.jpg"