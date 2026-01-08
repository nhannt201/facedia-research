"""
Alternative Solution: Add Context Padding Around Crops
======================================================

Instead of training new model, modify API to add padding around detected boxes.

BEFORE: Crop exactly at bbox boundaries (8-42px) → resize to 224x224 (15x upscale)
AFTER:  Crop with 2x padding (context) (16-84px) → resize to 224x224 (7.5x upscale)

This preserves more context and reduces extreme upscaling.
"""

def crop_with_context(image, bbox, padding_factor=2.0):
    """
    Crop image with context padding around bbox.
    
    Args:
        image: PIL Image
        bbox: [x1, y1, x2, y2]
        padding_factor: Multiplier for bbox size (2.0 = double size)
    
    Returns:
        Cropped PIL Image with context
    """
    from PIL import Image
    import numpy as np
    
    img_width, img_height = image.size
    x1, y1, x2, y2 = bbox
    
    # Calculate bbox center and size
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    bbox_w = x2 - x1
    bbox_h = y2 - y1
    
    # Expand bbox by padding_factor
    new_w = bbox_w * padding_factor
    new_h = bbox_h * padding_factor
    
    # Calculate new coordinates (centered on original bbox)
    new_x1 = max(0, int(center_x - new_w / 2))
    new_y1 = max(0, int(center_y - new_h / 2))
    new_x2 = min(img_width, int(center_x + new_w / 2))
    new_y2 = min(img_height, int(center_y + new_h / 2))
    
    # Crop with context
    cropped = image.crop((new_x1, new_y1, new_x2, new_y2))
    
    return cropped


# Example usage in api/app/models.py:
# Replace: cropped = crop_image(img, box['bbox'])
# With:    cropped = crop_with_context(img, box['bbox'], padding_factor=2.0)
