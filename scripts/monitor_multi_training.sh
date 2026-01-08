#!/bin/bash
# Monitor training progress

echo "==================================="
echo "MONITORING TRAINING PROGRESS"
echo "==================================="
echo ""

while true; do
    clear
    echo "==================================="
    echo "TRAINING STATUS - $(date '+%H:%M:%S')"
    echo "==================================="
    echo ""
    
    # Check if process is running
    if ps aux | grep -q "[t]rain_multiple_architectures"; then
        echo "✅ Training is RUNNING"
        echo ""
        
        # Show current experiment
        if tail -100 training_outputs/multi_arch_training.log 2>/dev/null | grep -q "EXPERIMENT:"; then
            echo "📝 Current Experiment:"
            tail -100 training_outputs/multi_arch_training.log | grep "EXPERIMENT:" | tail -1
            echo ""
        fi
        
        # Show latest epoch
        if tail -50 training_outputs/multi_arch_training.log 2>/dev/null | grep -q "Epoch"; then
            echo "📊 Latest Progress:"
            tail -50 training_outputs/multi_arch_training.log | grep -E "Epoch [0-9]+/" | tail -1
            echo ""
        fi
        
        # Show completion status
        echo "🔄 Completed Experiments:"
        grep -c "Complete: 2026" training_outputs/multi_arch_training.log 2>/dev/null || echo "0"
        echo ""
        
    else
        echo "⏹️  Training has STOPPED"
        echo ""
        
        # Show results if complete
        if grep -q "COMPARISON" training_outputs/multi_arch_training.log 2>/dev/null; then
            echo "🏆 TRAINING COMPLETE!"
            echo ""
            echo "Results:"
            tail -30 training_outputs/multi_arch_training.log | grep -A 10 "COMPARISON"
        fi
        
        break
    fi
    
    echo "==================================="
    echo "Press Ctrl+C to stop monitoring"
    echo "==================================="
    
    sleep 30
done
