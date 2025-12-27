#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./train_yolov8.sh data.yaml --epochs 100 --img 640 --batch 16

if [ ! -f ".venv/bin/activate" ]; then
  echo "Virtual environment not found. Run scripts/setup_env.sh first." >&2
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if [ $# -lt 1 ]; then
  echo "Usage: $0 path/to/data.yaml [ultralytics yolo args...]" >&2
  exit 1
fi

DATA=$1
shift

# Normalize arguments: allow `--key value`, `--key=value`, or `key=value` and convert to key=value
YOLO_ARGS=()
while [ "$#" -gt 0 ]; do
  a="$1"
  if [[ "$a" == --*=* ]]; then
    key="${a%%=*}"
    val="${a#*=}"
    key="${key#--}"
    # Alias mappings (common shorthands)
    if [ "$key" = "img" ]; then key="imgsz"; fi
    if [ "$key" = "gpu" ]; then key="device"; fi
    if [ "$key" = "optim" ]; then key="optimizer"; fi
    # keeping 'ema' as-is; if unsupported, remove it from args by using --no-ema
    YOLO_ARGS+=("$key=$val")
    shift
  elif [[ "$a" == --* ]]; then
    key="${a#--}"
    # Alias mappings (common shorthands)
    if [ "$key" = "img" ]; then key="imgsz"; fi
    if [ "$key" = "gpu" ]; then key="device"; fi
    if [ "$key" = "optim" ]; then key="optimizer"; fi
    if [ "$#" -ge 2 ] && [[ "$2" != --* ]]; then
      val="$2"
      YOLO_ARGS+=("$key=$val")
      shift 2
    else
      # Flag with no value, set to 1
      YOLO_ARGS+=("$key=1")
      shift
    fi
  else
    # pass through existing key=value or bare args
    YOLO_ARGS+=("$a")
    shift
  fi
done

# Use Ultralytics 'yolo' CLI
yolo train data="$DATA" "${YOLO_ARGS[@]}"
