"""
Configuration management for FaceDia API.
"""

import os
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional


# Auto-detect base directory
def _get_base_dir() -> Path:
    """Get base directory for the application."""
    # Check if running in Docker
    if os.path.exists("/app"):
        return Path("/app")
    # Otherwise use parent of 'app' directory (api/)
    return Path(__file__).parent.parent


BASE_DIR = _get_base_dir()


@dataclass
class DetectionConfig:
    """Detection model configuration."""
    model_path: str = ""
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    
    def __post_init__(self):
        if not self.model_path:
            self.model_path = str(BASE_DIR / "models/detection/model.onnx")


@dataclass
class ClassificationConfig:
    """Classification model configuration."""
    model_path: str = ""
    metadata_path: str = ""
    min_score: float = 0.05
    exclude_classes: List[str] = field(default_factory=lambda: ["N_LoChanLong"])
    use_context_padding: bool = False
    padding_factor: float = 2.0
    min_crop_size: int = 20  # Minimum bbox size (width or height) to classify
    
    def __post_init__(self):
        if not self.model_path:
            self.model_path = str(BASE_DIR / "models/classification/model.tflite")
        if not self.metadata_path:
            self.metadata_path = str(BASE_DIR / "models/classification/model_metadata.json")



@dataclass
class QueueConfig:
    """Request queue configuration."""
    max_size: int = 50
    timeout_seconds: int = 60
    max_concurrent: int = 4


@dataclass
class StorageConfig:
    """Storage configuration."""
    save_images: bool = True
    images_dir: str = ""
    max_image_size_mb: int = 10
    
    def __post_init__(self):
        if not self.images_dir:
            self.images_dir = str(BASE_DIR / "datasets")


@dataclass
class AppConfig:
    """Main application configuration."""
    api_key: str = "Apikey detectAcneRandomFace2001VNZ"
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    classification: ClassificationConfig = field(default_factory=ClassificationConfig)
    queue: QueueConfig = field(default_factory=QueueConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    
    @classmethod
    def from_json(cls, json_path: str) -> "AppConfig":
        """Load configuration from JSON file."""
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        def resolve_path(p: str) -> str:
            """Resolve relative paths to absolute."""
            if not p:
                return p
            path = Path(p)
            if path.is_absolute():
                return str(path)
            return str(BASE_DIR / p)
        
        return cls(
            api_key=data.get("API_KEY", cls.api_key),
            host=data.get("HOST", cls.host),
            port=data.get("PORT", cls.port),
            debug=data.get("DEBUG", cls.debug),
            detection=DetectionConfig(
                model_path=resolve_path(data.get("DETECTION", {}).get("MODEL_PATH", "")),
                confidence_threshold=data.get("DETECTION", {}).get("CONFIDENCE_THRESHOLD", DetectionConfig.confidence_threshold),
                iou_threshold=data.get("DETECTION", {}).get("IOU_THRESHOLD", DetectionConfig.iou_threshold),
            ),
            classification=ClassificationConfig(
                model_path=resolve_path(data.get("CLASSIFICATION", {}).get("MODEL_PATH", "")),
                metadata_path=resolve_path(data.get("CLASSIFICATION", {}).get("METADATA_PATH", "")),
                min_score=data.get("CLASSIFICATION", {}).get("MIN_SCORE", ClassificationConfig.min_score),
                exclude_classes=data.get("CLASSIFICATION", {}).get("EXCLUDE_CLASSES", ClassificationConfig().exclude_classes),
                use_context_padding=data.get("CLASSIFICATION", {}).get("USE_CONTEXT_PADDING", ClassificationConfig.use_context_padding),
                padding_factor=data.get("CLASSIFICATION", {}).get("PADDING_FACTOR", ClassificationConfig.padding_factor),
                min_crop_size=data.get("CLASSIFICATION", {}).get("MIN_CROP_SIZE", ClassificationConfig.min_crop_size),
            ),
            queue=QueueConfig(
                max_size=data.get("QUEUE", {}).get("MAX_SIZE", QueueConfig.max_size),
                timeout_seconds=data.get("QUEUE", {}).get("TIMEOUT_SECONDS", QueueConfig.timeout_seconds),
                max_concurrent=data.get("QUEUE", {}).get("MAX_CONCURRENT", QueueConfig.max_concurrent),
            ),
            storage=StorageConfig(
                save_images=data.get("STORAGE", {}).get("SAVE_IMAGES", StorageConfig.save_images),
                images_dir=resolve_path(data.get("STORAGE", {}).get("IMAGES_DIR", "")),
                max_image_size_mb=data.get("STORAGE", {}).get("MAX_IMAGE_SIZE_MB", StorageConfig.max_image_size_mb),
            ),
        )
    
    @classmethod
    def from_env(cls) -> "AppConfig":
        """Load configuration from environment variables with JSON fallback."""
        # Try multiple config paths
        config_paths = [
            os.environ.get("CONFIG_PATH", ""),
            str(BASE_DIR / "config/config.json"),
            "/app/config/config.json",
        ]
        
        config_path = None
        for p in config_paths:
            if p and os.path.exists(p):
                config_path = p
                break
        
        if config_path:
            config = cls.from_json(config_path)
        else:
            config = cls()
        
        # Override with environment variables
        if os.environ.get("API_KEY"):
            config.api_key = os.environ["API_KEY"]
        if os.environ.get("HOST"):
            config.host = os.environ["HOST"]
        if os.environ.get("PORT"):
            config.port = int(os.environ["PORT"])
        if os.environ.get("DEBUG"):
            config.debug = os.environ["DEBUG"].lower() in ("true", "1", "yes")
        
        # Detection overrides
        if os.environ.get("DETECTION_MODEL_PATH"):
            config.detection.model_path = os.environ["DETECTION_MODEL_PATH"]
        if os.environ.get("DETECTION_CONFIDENCE"):
            config.detection.confidence_threshold = float(os.environ["DETECTION_CONFIDENCE"])
        
        # Classification overrides
        if os.environ.get("CLASSIFICATION_MODEL_PATH"):
            config.classification.model_path = os.environ["CLASSIFICATION_MODEL_PATH"]
        if os.environ.get("CLASSIFICATION_MIN_SCORE"):
            config.classification.min_score = float(os.environ["CLASSIFICATION_MIN_SCORE"])
        if os.environ.get("CLASSIFICATION_USE_CONTEXT_PADDING"):
            config.classification.use_context_padding = os.environ["CLASSIFICATION_USE_CONTEXT_PADDING"].lower() in ("true","1","yes")
        if os.environ.get("CLASSIFICATION_PADDING_FACTOR"):
            config.classification.padding_factor = float(os.environ["CLASSIFICATION_PADDING_FACTOR"])
        if os.environ.get("CLASSIFICATION_MIN_CROP_SIZE"):
            config.classification.min_crop_size = int(os.environ["CLASSIFICATION_MIN_CROP_SIZE"])
        
        return config


# Global config instance
_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """Get or create the global config instance."""
    global _config
    if _config is None:
        _config = AppConfig.from_env()
    return _config


def reload_config():
    """Reload configuration from source."""
    global _config
    _config = AppConfig.from_env()
    return _config
