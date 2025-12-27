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
# Boolean keys that must be True/False in Ultralytics config
BOOL_KEYS=(augment resume cache rect shuffle)
# Keys to skip because older Ultralytics CLI may not accept them
SKIP_KEYS=(ema)

in_list() {
  local item="$1"; shift
  for x in "$@"; do
    if [ "$x" = "$item" ]; then
      return 0
    fi
  done
  return 1
}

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

    # skip unsupported keys
    if in_list "$key" "${SKIP_KEYS[@]}"; then
      echo "Warning: skipping unsupported CLI arg: $key" >&2
      shift
      continue
    fi

    # normalize boolean values
    if in_list "$key" "${BOOL_KEYS[@]}"; then
      if [[ "$val" == "1" || "$val" == "true" || "$val" == "True" ]]; then val="True"; fi
      if [[ "$val" == "0" || "$val" == "false" || "$val" == "False" ]]; then val="False"; fi
    fi

    YOLO_ARGS+=("$key=$val")
    shift
  elif [[ "$a" == --* ]]; then
    key="${a#--}"
    # Alias mappings (common shorthands)
    if [ "$key" = "img" ]; then key="imgsz"; fi
    if [ "$key" = "gpu" ]; then key="device"; fi
    if [ "$key" = "optim" ]; then key="optimizer"; fi

    # skip unsupported keys
    if in_list "$key" "${SKIP_KEYS[@]}"; then
      echo "Warning: skipping unsupported CLI flag: $key" >&2
      shift
      continue
    fi

    if [ "$#" -ge 2 ] && [[ "$2" != --* ]]; then
      val="$2"
      # normalize boolean values
      if in_list "$key" "${BOOL_KEYS[@]}"; then
        if [[ "$val" == "1" || "$val" == "true" || "$val" == "True" ]]; then val="True"; fi
        if [[ "$val" == "0" || "$val" == "false" || "$val" == "False" ]]; then val="False"; fi
      fi
      YOLO_ARGS+=("$key=$val")
      shift 2
    else
      # Flag with no value -> treat as True
      YOLO_ARGS+=("$key=True")
      shift
    fi
  else
    # pass through existing key=value or bare args
    if [[ "$a" == *=* ]]; then
      key="${a%%=*}"
      val="${a#*=}"
      # Alias mappings
      if [ "$key" = "img" ]; then key="imgsz"; fi
      if [ "$key" = "gpu" ]; then key="device"; fi
      if [ "$key" = "optim" ]; then key="optimizer"; fi
      # skip unsupported keys
      if in_list "$key" "${SKIP_KEYS[@]}"; then
        echo "Warning: skipping unsupported arg: $key" >&2
      else
        # normalize boolean-like values for known bool keys
        if in_list "$key" "${BOOL_KEYS[@]}"; then
          if [[ "$val" == "1" || "$val" == "true" || "$val" == "True" ]]; then val="True"; fi
          if [[ "$val" == "0" || "$val" == "false" || "$val" == "False" ]]; then val="False"; fi
        fi
        YOLO_ARGS+=("$key=$val")
      fi
    else
      YOLO_ARGS+=("$a")
    fi
    shift
  fi
done

# Debug: show final resolved args
echo "Resolved YOLO args: ${YOLO_ARGS[*]}" >&2

# Handle accumulate if provided (Ultralytics CLI in this env doesn't accept 'accumulate' arg)
# We convert accumulate by multiplying batch*accumulate -> new batch (use with care, may OOM)
ACC=""
for i in "${!YOLO_ARGS[@]}"; do
  arg="${YOLO_ARGS[$i]}"
  if [[ "$arg" == accumulate=* ]]; then
    ACC="${arg#accumulate=}"
    unset 'YOLO_ARGS[$i]'
  fi
done

if [ -n "$ACC" ]; then
  # find batch
  BATCH_INDEX=-1
  BATCH_VAL=""
  for i in "${!YOLO_ARGS[@]}"; do
    if [[ "${YOLO_ARGS[$i]}" == batch=* ]]; then
      BATCH_INDEX=$i
      BATCH_VAL="${YOLO_ARGS[$i]#batch=}"
      break
    fi
  done
  if [ "$BATCH_INDEX" -ne -1 ] && [ -n "$BATCH_VAL" ]; then
    # compute new batch
    new_batch=$((BATCH_VAL * ACC))
    YOLO_ARGS[$BATCH_INDEX]="batch=$new_batch"
    echo "Note: converted accumulate=$ACC and batch=$BATCH_VAL to batch=$new_batch (effective)." >&2
    echo "If you encounter OOM, reduce batch or accumulate in a subsequent run." >&2
  else
    echo "Note: accumulate specified ($ACC) but batch not found; accumulate will be ignored by yolo CLI." >&2
  fi
fi

# Use Ultralytics 'yolo' CLI
yolo train data="$DATA" "${YOLO_ARGS[@]}"
