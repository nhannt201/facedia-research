#!/bin/bash
# Monitor all running classification experiments

echo "=========================================="
echo "CLASSIFICATION EXPERIMENTS STATUS"
echo "=========================================="
echo ""

# Check running processes
echo "Running Processes:"
ps aux | grep "experimental_training.py" | grep -v grep | awk '{print "  PID " $2 ": " $15 " " $16}'

if [ $? -ne 0 ]; then
    echo "  No training processes running"
fi

echo ""
echo "=========================================="
echo "LOG TAILS (last 15 lines each)"
echo "=========================================="

# Focal Loss
if [ -f training_logs/focal_experiment.log ]; then
    echo ""
    echo "--- FOCAL LOSS ---"
    tail -15 training_logs/focal_experiment.log | grep -E "(Epoch|loss|accuracy|Phase|Preparing|Creating|Found)" || echo "  Waiting for output..."
fi

# Mixup
if [ -f training_logs/mixup_experiment.log ]; then
    echo ""
    echo "--- MIXUP ---"
    tail -15 training_logs/mixup_experiment.log | grep -E "(Epoch|loss|accuracy|Phase|Preparing|Creating|Found)" || echo "  Waiting for output..."
fi

# Light Regularization
if [ -f training_logs/light_experiment.log ]; then
    echo ""
    echo "--- LIGHT REGULARIZATION ---"
    tail -15 training_logs/light_experiment.log | grep -E "(Epoch|loss|accuracy|Phase|Preparing|Creating|Found)" || echo "  Waiting for output..."
fi

echo ""
echo "=========================================="
echo "ESTIMATED TIME REMAINING"
echo "=========================================="
echo "Each experiment: ~1.5-2 hours (40+20 epochs)"
echo ""
echo "To monitor individual logs:"
echo "  tail -f training_logs/focal_experiment.log"
echo "  tail -f training_logs/mixup_experiment.log"
echo "  tail -f training_logs/light_experiment.log"
echo ""
echo "To kill all:"
echo "  pkill -f experimental_training.py"
