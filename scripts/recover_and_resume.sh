#!/usr/bin/env bash
set -euo pipefail

# recover_and_resume.sh
# Usage:
#   ./scripts/recover_and_resume.sh --run-dir training/yolov8m_aug_150ep --batch 4 --accumulate 5 --lr0 0.002 [other yolo args...]

RUN_DIR="training/yolov8m_aug_150ep"
BATCH=4
ACC=1
LR0=0.002
EPOCHS=150
EXTRA_ARGS=()

while [ "$#" -gt 0 ]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --accumulate) ACC="$2"; shift 2 ;;
    --lr0) LR0="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --no-mosaic) MOSAIC=0; shift ;;
    --*) EXTRA_ARGS+=("${1#--}=$2"); shift 2 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

WEIGHTS_DIR="$RUN_DIR/weights"
LAST="$WEIGHTS_DIR/last.pt"
BEST="$WEIGHTS_DIR/best.pt"

if [ ! -d "$WEIGHTS_DIR" ]; then
  echo "Weights directory not found: $WEIGHTS_DIR" >&2
  exit 1
fi

if [ -f "$LAST" ]; then
  echo "Backing up corrupted last.pt -> last.pt.corrupt"
  mv "$LAST" "$LAST.corrupt"
fi

if [ ! -f "$BEST" ]; then
  echo "No best.pt found in $WEIGHTS_DIR. Cannot recover." >&2
  exit 1
fi

# copy best -> last
cp "$BEST" "$LAST"
echo "Recovered last.pt from best.pt"

# compute effective batch if accumulate > 1
eff_batch=$BATCH
if [ "$ACC" -gt 1 ]; then
  eff_batch=$((BATCH * ACC))
  echo "Effective batch (batch * accumulate) = $eff_batch (batch=$BATCH, accumulate=$ACC)"
fi

# build train args
TRAIN_ARGS=(
  dataset/data.yaml
  model="$LAST"
  resume=1
  epochs=$EPOCHS
  imgsz=640
  batch=$eff_batch
  device=0
  workers=$(nproc)
  lr0=$LR0
  optimizer=AdamW
  project=training
  name=${RUN_DIR##*/}_resume
)

# append extra args
TRAIN_ARGS+=("${EXTRA_ARGS[@]}")

# show command
echo "Running: ./scripts/train_yolov8.sh ${TRAIN_ARGS[*]}"

# run training
./scripts/train_yolov8.sh "${TRAIN_ARGS[@]}"
