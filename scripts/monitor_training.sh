#!/bin/bash
# =============================================================================
# Monitor Training Progress
# Shows live status of both Detection and Classification training
# =============================================================================

PROJECT_DIR="/home/nhan/facedia-research"
LOG_DIR="$PROJECT_DIR/training_logs"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

clear
echo -e "${BLUE}=============================================="
echo -e "  FaceDia Training Monitor"
echo -e "  $(date)"
echo -e "==============================================${NC}"
echo ""

# Check Detection
DET_PID_FILE="$LOG_DIR/detection.pid"
DET_LOG_FILE="$LOG_DIR/detection.log.path"

if [ -f "$DET_PID_FILE" ]; then
    DET_PID=$(cat "$DET_PID_FILE")
    DET_LOG=$(cat "$DET_LOG_FILE" 2>/dev/null)
    
    if ps -p $DET_PID > /dev/null 2>&1; then
        echo -e "${GREEN}[DETECTION]${NC} Running (PID: $DET_PID)"
        
        # Get progress from log
        if [ -f "$DET_LOG" ]; then
            # Find epoch progress
            EPOCH_LINE=$(grep -E "Epoch|epoch" "$DET_LOG" 2>/dev/null | tail -1)
            if [ -n "$EPOCH_LINE" ]; then
                echo -e "  Progress: $EPOCH_LINE"
            fi
            
            # Show last few lines
            echo -e "  ${YELLOW}Recent log:${NC}"
            tail -5 "$DET_LOG" 2>/dev/null | sed 's/^/    /'
        fi
    else
        echo -e "${RED}[DETECTION]${NC} Completed or stopped"
        
        # Check for success
        if [ -f "$DET_LOG" ] && grep -q "ONNX model" "$DET_LOG"; then
            echo -e "  ${GREEN}✓ Model exported successfully${NC}"
        fi
    fi
else
    echo -e "${YELLOW}[DETECTION]${NC} Not started"
fi

echo ""

# Check Classification
CLS_PID_FILE="$LOG_DIR/classification.pid"
CLS_LOG_FILE="$LOG_DIR/classification.log.path"

if [ -f "$CLS_PID_FILE" ]; then
    CLS_PID=$(cat "$CLS_PID_FILE")
    CLS_LOG=$(cat "$CLS_LOG_FILE" 2>/dev/null)
    
    if ps -p $CLS_PID > /dev/null 2>&1; then
        echo -e "${GREEN}[CLASSIFICATION]${NC} Running (PID: $CLS_PID)"
        
        if [ -f "$CLS_LOG" ]; then
            # Find epoch progress
            EPOCH_LINE=$(grep -E "Epoch|epoch" "$CLS_LOG" 2>/dev/null | tail -1)
            if [ -n "$EPOCH_LINE" ]; then
                echo -e "  Progress: $EPOCH_LINE"
            fi
            
            # Show last few lines
            echo -e "  ${YELLOW}Recent log:${NC}"
            tail -5 "$CLS_LOG" 2>/dev/null | sed 's/^/    /'
        fi
    else
        echo -e "${RED}[CLASSIFICATION]${NC} Completed or stopped"
        
        # Check for success
        if [ -f "$CLS_LOG" ] && grep -q "TFLite" "$CLS_LOG"; then
            echo -e "  ${GREEN}✓ Model exported successfully${NC}"
        fi
    fi
else
    echo -e "${YELLOW}[CLASSIFICATION]${NC} Not started"
fi

echo ""
echo -e "${BLUE}==============================================${NC}"

# Check output models
echo ""
echo -e "${YELLOW}Output Models:${NC}"

DET_MODEL="$PROJECT_DIR/api/models/detection/model.onnx"
if [ -f "$DET_MODEL" ]; then
    SIZE=$(du -h "$DET_MODEL" | cut -f1)
    MOD_TIME=$(stat -c %y "$DET_MODEL" 2>/dev/null | cut -d'.' -f1)
    echo -e "  ${GREEN}✓${NC} Detection: $DET_MODEL ($SIZE, $MOD_TIME)"
else
    echo -e "  ${RED}✗${NC} Detection: Not found"
fi

CLS_MODEL="$PROJECT_DIR/api/models/classification/model.tflite"
if [ -f "$CLS_MODEL" ]; then
    SIZE=$(du -h "$CLS_MODEL" | cut -f1)
    MOD_TIME=$(stat -c %y "$CLS_MODEL" 2>/dev/null | cut -d'.' -f1)
    echo -e "  ${GREEN}✓${NC} Classification: $CLS_MODEL ($SIZE, $MOD_TIME)"
else
    echo -e "  ${RED}✗${NC} Classification: Not found"
fi

echo ""
echo "Commands:"
echo "  Watch detection:      tail -f \$(cat $DET_LOG_FILE)"
echo "  Watch classification: tail -f \$(cat $CLS_LOG_FILE)"
echo "  Stop all:             pkill -f optimized_training"
