#!/bin/bash
# =============================================================================
# FaceDia Training Pipeline - Detection & Classification
# Usage: ./train_all.sh [detection|classification|all]
# Logs output to file, use tail -f to monitor
# =============================================================================

set -e

MODE="${1:-all}"
PROJECT_DIR="/home/nhan/facedia-research"
LOG_DIR="$PROJECT_DIR/training_logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PYTHON="$PROJECT_DIR/.venv/bin/python"

# Paths
VOTT_JSON="/mnt/e/FaceDiaLabs/datasets/facedia/VOTT2025/vott-json-export/FaceDiaVOTT2025-export.json"
VOTT_IMAGES="/mnt/e/FaceDiaLabs/datasets/facedia/VOTT2025/vott-json-export"
CLASSIFICATION_DATA="/mnt/e/FaceDiaLabs/datasets/facedia/AnceSkin_Dataset_NEW"
DATASET_OUT="$PROJECT_DIR/dataset_new"

mkdir -p "$LOG_DIR"

# Colors for terminal
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log() {
    echo -e "${GREEN}[$(date '+%H:%M:%S')]${NC} $1"
}

error() {
    echo -e "${RED}[ERROR]${NC} $1" >&2
}

# =============================================================================
# DETECTION TRAINING
# =============================================================================
train_detection() {
    local LOG_FILE="$LOG_DIR/detection_$TIMESTAMP.log"
    
    log "Starting DETECTION training..."
    log "Log file: $LOG_FILE"
    log "Use: tail -f $LOG_FILE"
    echo ""
    
    # Step 1: Convert VoTT to YOLO format
    log "Step 1: Converting VoTT data to YOLO format..."
    
    $PYTHON "$PROJECT_DIR/scripts/convert_vott_to_yolo.py" \
        --vott "$VOTT_JSON" \
        --images-dir "$VOTT_IMAGES" \
        --out-dir "$DATASET_OUT" \
        --val-split 0.2 \
        >> "$LOG_FILE" 2>&1
    
    # Check dataset created
    TRAIN_COUNT=$(ls "$DATASET_OUT/images/train/" 2>/dev/null | wc -l)
    VAL_COUNT=$(ls "$DATASET_OUT/images/val/" 2>/dev/null | wc -l)
    log "Dataset: $TRAIN_COUNT train, $VAL_COUNT val images"
    
    # Step 2: Train YOLOv8
    log "Step 2: Training YOLOv8 (100 epochs)..."
    log "This will take a while. Monitor with: tail -f $LOG_FILE"
    
    cd "$PROJECT_DIR"
    source .venv/bin/activate
    
    # Run YOLO training (logs to file)
    yolo detect train \
        data="$DATASET_OUT/data.yaml" \
        model=yolov8m.pt \
        epochs=100 \
        imgsz=640 \
        batch=16 \
        patience=30 \
        device=0 \
        workers=4 \
        project="$PROJECT_DIR/training_outputs/detection" \
        name="run_$TIMESTAMP" \
        exist_ok=True \
        pretrained=True \
        optimizer=AdamW \
        lr0=0.001 \
        close_mosaic=10 \
        augment=True \
        >> "$LOG_FILE" 2>&1
    
    # Step 3: Export to ONNX
    log "Step 3: Exporting model to ONNX..."
    
    BEST_MODEL="$PROJECT_DIR/training_outputs/detection/run_$TIMESTAMP/weights/best.pt"
    
    if [ -f "$BEST_MODEL" ]; then
        yolo export model="$BEST_MODEL" format=onnx imgsz=640 simplify=True >> "$LOG_FILE" 2>&1
        
        # Copy to API models
        ONNX_MODEL="${BEST_MODEL%.pt}.onnx"
        if [ -f "$ONNX_MODEL" ]; then
            cp "$ONNX_MODEL" "$PROJECT_DIR/api/models/detection/model.onnx"
            log "Model exported to: $PROJECT_DIR/api/models/detection/model.onnx"
        fi
    else
        error "Best model not found: $BEST_MODEL"
    fi
    
    log "Detection training completed! Check $LOG_FILE for details"
}

# =============================================================================
# CLASSIFICATION TRAINING
# =============================================================================
train_classification() {
    local LOG_FILE="$LOG_DIR/classification_$TIMESTAMP.log"
    
    log "Starting CLASSIFICATION training..."
    log "Log file: $LOG_FILE"
    log "Use: tail -f $LOG_FILE"
    echo ""
    
    cd "$PROJECT_DIR"
    source .venv/bin/activate
    
    # Run classification training
    $PYTHON "$PROJECT_DIR/classification/scripts/train_classifier.py" \
        --dataset "$CLASSIFICATION_DATA" \
        --output "$PROJECT_DIR/training_outputs/classification/run_$TIMESTAMP" \
        --epochs 50 \
        --batch-size 32 \
        --fine-tune-epochs 20 \
        >> "$LOG_FILE" 2>&1
    
    # Copy to API models
    BEST_MODEL="$PROJECT_DIR/training_outputs/classification/run_$TIMESTAMP"
    if [ -d "$BEST_MODEL" ]; then
        cp "$BEST_MODEL/model.tflite" "$PROJECT_DIR/api/models/classification/" 2>/dev/null || true
        cp "$BEST_MODEL/model_fp16.tflite" "$PROJECT_DIR/api/models/classification/" 2>/dev/null || true
        cp "$BEST_MODEL/model_metadata.json" "$PROJECT_DIR/api/models/classification/" 2>/dev/null || true
        log "Model exported to: $PROJECT_DIR/api/models/classification/"
    fi
    
    log "Classification training completed! Check $LOG_FILE for details"
}

# =============================================================================
# MAIN
# =============================================================================
echo ""
echo "=============================================="
echo "  FaceDia Training Pipeline"
echo "  Mode: $MODE"
echo "  Time: $(date)"
echo "=============================================="
echo ""

case $MODE in
    detection)
        train_detection
        ;;
    classification)
        train_classification
        ;;
    all)
        train_detection
        echo ""
        train_classification
        ;;
    *)
        echo "Usage: $0 [detection|classification|all]"
        exit 1
        ;;
esac

echo ""
log "All done! Check logs in $LOG_DIR"
