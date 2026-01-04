#!/bin/bash
# =============================================================================
# FaceDia Full Training Pipeline
# Runs Detection and Classification training in parallel
# =============================================================================

set -e

PROJECT_DIR="/home/nhan/facedia-research"
LOG_DIR="$PROJECT_DIR/training_logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PYTHON="$PROJECT_DIR/.venv/bin/python"

mkdir -p "$LOG_DIR"

echo "=============================================="
echo "  FaceDia Full Training Pipeline"
echo "  Time: $(date)"
echo "=============================================="
echo ""

# Kill any existing training processes
pkill -f "optimized_training.py" 2>/dev/null || true
sleep 2

# Start Detection Training in background
echo "[1] Starting DETECTION training (2-stage: 640->896)..."
echo "    Stage 1: imgsz=640, 80 epochs (learn patterns)"
echo "    Stage 2: imgsz=896, 30 epochs (fine-tune small objects)"
DET_LOG="$LOG_DIR/detection_$TIMESTAMP.log"
nohup $PYTHON "$PROJECT_DIR/scripts/optimized_training.py" \
    --mode detection \
    --epochs-stage1 80 \
    --epochs-stage2 30 \
    --batch-det 16 \
    > "$DET_LOG" 2>&1 &
DET_PID=$!
echo "    PID: $DET_PID"
echo "    Log: $DET_LOG"

# Wait a bit then start Classification
sleep 5

# Start Classification Training in background
echo "[2] Starting CLASSIFICATION training..."
CLS_LOG="$LOG_DIR/classification_$TIMESTAMP.log"
nohup $PYTHON "$PROJECT_DIR/scripts/optimized_training.py" \
    --mode classification \
    --epochs-cls 80 \
    --fine-tune-epochs 30 \
    --batch-cls 32 \
    > "$CLS_LOG" 2>&1 &
CLS_PID=$!
echo "    PID: $CLS_PID"
echo "    Log: $CLS_LOG"

echo ""
echo "=============================================="
echo "  Both trainings started!"
echo "=============================================="
echo ""
echo "Monitor with:"
echo "  tail -f $DET_LOG"
echo "  tail -f $CLS_LOG"
echo ""
echo "Or use: $PROJECT_DIR/scripts/monitor_training.sh"
echo ""

# Save PIDs for monitoring
echo "$DET_PID" > "$LOG_DIR/detection.pid"
echo "$CLS_PID" > "$LOG_DIR/classification.pid"
echo "$DET_LOG" > "$LOG_DIR/detection.log.path"
echo "$CLS_LOG" > "$LOG_DIR/classification.log.path"

echo "PIDs saved. Training running in background."
