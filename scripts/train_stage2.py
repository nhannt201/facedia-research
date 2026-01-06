#!/usr/bin/env python3
"""
Stage 2 Training Script for Detection Model
Fine-tune at higher resolution (896) for better small object detection
"""

import os
import sys
import logging
from pathlib import Path
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def train_stage2(
    stage1_weights: str,
    data_yaml: str,
    output_dir: str,
    epochs: int = 50,
    imgsz: int = 896,
    batch_size: int = 8
):
    """
    Stage 2 training with higher resolution
    """
    from ultralytics import YOLO
    import torch
    
    # Check GPU
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logger.info(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        logger.warning("No GPU available, training will be slow!")
    
    # Verify Stage 1 weights exist
    if not os.path.exists(stage1_weights):
        raise FileNotFoundError(f"Stage 1 weights not found: {stage1_weights}")
    
    logger.info(f"Loading Stage 1 weights from: {stage1_weights}")
    
    # Load model from Stage 1
    model = YOLO(stage1_weights)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info("="*60)
    logger.info(f"🚀 STAGE 2 TRAINING")
    logger.info(f"   Resolution: {imgsz}px")
    logger.info(f"   Epochs: {epochs}")
    logger.info(f"   Batch Size: {batch_size}")
    logger.info("="*60)
    
    # Stage 2 training config - fine-tuning with reduced augmentation
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        
        # Lower learning rate for fine-tuning
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=3,
        
        # Reduced augmentation for fine-tuning
        mosaic=0.2,
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.0,
        
        # Keep some basic augmentation
        degrees=5.0,
        translate=0.05,
        scale=0.3,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.3,
        
        # Training settings
        optimizer='AdamW',
        weight_decay=0.0005,
        patience=20,  # Early stopping
        
        # Performance settings
        workers=8,
        cache=False,  # Don't cache to save RAM
        amp=True,
        
        # Output
        project=output_dir,
        name='',
        exist_ok=True,
        save=True,
        save_period=10,
        
        # Logging
        verbose=True,
        plots=True,
    )
    
    logger.info("="*60)
    logger.info("✅ STAGE 2 TRAINING COMPLETED!")
    logger.info("="*60)
    
    # Print final metrics
    if hasattr(results, 'results_dict'):
        metrics = results.results_dict
        logger.info(f"Final Metrics:")
        logger.info(f"  - mAP50: {metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
        logger.info(f"  - mAP50-95: {metrics.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
        logger.info(f"  - Precision: {metrics.get('metrics/precision(B)', 'N/A'):.4f}")
        logger.info(f"  - Recall: {metrics.get('metrics/recall(B)', 'N/A'):.4f}")
    
    return results


def export_model(weights_path: str, output_path: str):
    """Export to ONNX format"""
    from ultralytics import YOLO
    
    logger.info(f"Exporting model to ONNX: {output_path}")
    
    model = YOLO(weights_path)
    model.export(
        format='onnx',
        imgsz=896,
        simplify=True,
        opset=12,
        dynamic=False
    )
    
    # Move to target location
    onnx_path = weights_path.replace('.pt', '.onnx')
    if os.path.exists(onnx_path):
        import shutil
        shutil.copy(onnx_path, output_path)
        logger.info(f"✅ ONNX model saved to: {output_path}")
    
    return output_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Stage 2 Detection Training")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--imgsz", type=int, default=896, help="Image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--export", action="store_true", help="Export to ONNX after training")
    
    args = parser.parse_args()
    
    # Paths
    BASE_DIR = Path("/home/nhan/facedia-research")
    STAGE1_WEIGHTS = BASE_DIR / "training_outputs/detection_stage1/weights/best.pt"
    DATA_YAML = BASE_DIR / "dataset_optimized/data.yaml"
    OUTPUT_DIR = BASE_DIR / "training_outputs/detection_stage2"
    API_MODEL_PATH = BASE_DIR / "api/models/detection/model.onnx"
    
    # Setup logging to file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = BASE_DIR / f"training_logs/stage2_{timestamp}.log"
    
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)
    
    logger.info(f"Log file: {log_file}")
    
    try:
        # Run Stage 2 training
        results = train_stage2(
            stage1_weights=str(STAGE1_WEIGHTS),
            data_yaml=str(DATA_YAML),
            output_dir=str(OUTPUT_DIR),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch_size=args.batch
        )
        
        # Export to ONNX if requested
        if args.export:
            best_weights = OUTPUT_DIR / "weights/best.pt"
            if best_weights.exists():
                export_model(str(best_weights), str(API_MODEL_PATH))
            else:
                logger.warning(f"Best weights not found at {best_weights}")
        
        logger.info("🎉 All done!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
