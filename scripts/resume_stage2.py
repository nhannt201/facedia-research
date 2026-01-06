#!/usr/bin/env python3
"""
Resume Stage 2 Training and Export to ONNX
"""

import os
import sys
import shutil
import logging
from pathlib import Path
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def resume_training(
    checkpoint_path: str,
    data_yaml: str,
    output_dir: str,
    epochs: int = 50,
    imgsz: int = 896,
    batch_size: int = 8
):
    """Resume training from checkpoint"""
    from ultralytics import YOLO
    import torch
    
    # Check GPU
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logger.info(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
        # Clear GPU cache
        torch.cuda.empty_cache()
    else:
        logger.warning("No GPU available!")
        return None
    
    logger.info(f"Resuming from checkpoint: {checkpoint_path}")
    
    # Load model from checkpoint
    model = YOLO(checkpoint_path)
    
    logger.info("="*60)
    logger.info(f"🔄 RESUMING STAGE 2 TRAINING")
    logger.info(f"   Resolution: {imgsz}px")
    logger.info(f"   Total Epochs: {epochs}")
    logger.info(f"   Batch Size: {batch_size}")
    logger.info("="*60)
    
    # Resume training
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        resume=True,  # Resume from checkpoint
        
        # Keep same settings as before
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=0,  # No warmup when resuming
        
        # Reduced augmentation for fine-tuning
        mosaic=0.2,
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.0,
        
        degrees=5.0,
        translate=0.05,
        scale=0.3,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.3,
        
        optimizer='AdamW',
        weight_decay=0.0005,
        patience=15,
        
        workers=8,
        cache=False,
        amp=True,
        
        project=output_dir,
        name='',
        exist_ok=True,
        save=True,
        save_period=10,
        
        verbose=True,
        plots=True,
    )
    
    logger.info("="*60)
    logger.info("✅ TRAINING COMPLETED!")
    logger.info("="*60)
    
    return results


def export_to_onnx(weights_path: str, output_path: str, imgsz: int = 896):
    """Export model to ONNX format"""
    from ultralytics import YOLO
    
    logger.info(f"Exporting to ONNX: {weights_path}")
    
    model = YOLO(weights_path)
    
    # Export
    export_path = model.export(
        format='onnx',
        imgsz=imgsz,
        simplify=True,
        opset=12,
        dynamic=False,
        half=False  # Keep FP32 for compatibility
    )
    
    logger.info(f"Exported to: {export_path}")
    
    # Copy to target location
    if export_path and os.path.exists(export_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        shutil.copy(export_path, output_path)
        logger.info(f"✅ ONNX model copied to: {output_path}")
        
        # Show file size
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        logger.info(f"   Size: {size_mb:.1f} MB")
    
    return output_path


def validate_model(weights_path: str, data_yaml: str):
    """Run validation on the model"""
    from ultralytics import YOLO
    
    logger.info(f"Validating model: {weights_path}")
    
    model = YOLO(weights_path)
    results = model.val(data=data_yaml, imgsz=896, batch=8)
    
    logger.info("="*60)
    logger.info("📊 VALIDATION RESULTS")
    logger.info("="*60)
    logger.info(f"  mAP50:     {results.box.map50:.4f}")
    logger.info(f"  mAP50-95:  {results.box.map:.4f}")
    logger.info(f"  Precision: {results.box.mp:.4f}")
    logger.info(f"  Recall:    {results.box.mr:.4f}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Resume Stage 2 Training")
    parser.add_argument("--epochs", type=int, default=50, help="Total epochs")
    parser.add_argument("--imgsz", type=int, default=896, help="Image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--export", action="store_true", default=True, help="Export to ONNX after training")
    parser.add_argument("--validate-only", action="store_true", help="Only validate, don't train")
    
    args = parser.parse_args()
    
    # Paths
    BASE_DIR = Path("/home/nhan/facedia-research")
    CHECKPOINT = BASE_DIR / "training_outputs/detection_stage2/train/weights/last.pt"
    DATA_YAML = BASE_DIR / "dataset_optimized/data.yaml"
    OUTPUT_DIR = BASE_DIR / "training_outputs/detection_stage2/train"
    API_MODEL_PATH = BASE_DIR / "api/models/detection/model.onnx"
    
    # Setup logging to file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = BASE_DIR / f"training_logs/resume_stage2_{timestamp}.log"
    
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)
    
    logger.info(f"Log file: {log_file}")
    
    try:
        if args.validate_only:
            # Just validate
            best_weights = OUTPUT_DIR / "weights/best.pt"
            validate_model(str(best_weights), str(DATA_YAML))
        else:
            # Resume training
            results = resume_training(
                checkpoint_path=str(CHECKPOINT),
                data_yaml=str(DATA_YAML),
                output_dir=str(OUTPUT_DIR.parent),
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch_size=args.batch
            )
            
            # Export to ONNX
            if args.export:
                best_weights = OUTPUT_DIR / "weights/best.pt"
                if best_weights.exists():
                    # Validate first
                    validate_model(str(best_weights), str(DATA_YAML))
                    # Then export
                    export_to_onnx(str(best_weights), str(API_MODEL_PATH), args.imgsz)
                else:
                    logger.warning(f"Best weights not found: {best_weights}")
        
        logger.info("🎉 All done!")
        
    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
