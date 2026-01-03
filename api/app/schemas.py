"""
Pydantic schemas for API request/response.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Any
from datetime import datetime


# =============================================================================
# DETECTION SCHEMAS
# =============================================================================

class BoundingBox(BaseModel):
    """Single bounding box detection result."""
    x1: float = Field(..., description="Left coordinate")
    y1: float = Field(..., description="Top coordinate")
    x2: float = Field(..., description="Right coordinate")
    y2: float = Field(..., description="Bottom coordinate")


class ClassificationResult(BaseModel):
    """Single classification result."""
    type: str = Field(..., description="Class type (lowercase)")
    label: str = Field(..., description="Human-readable label")
    percent: float = Field(..., description="Confidence score (0-1)")


class BoxDetail(BaseModel):
    """Detection box with classification results."""
    x1: float
    y1: float
    x2: float
    y2: float
    data: List[ClassificationResult] = Field(default_factory=list)


class AverageResult(BaseModel):
    """Average classification result across all boxes."""
    type: str
    label: str
    percent: float


class DetectAcneResponse(BaseModel):
    """
    Response format for /detectAcne endpoint.
    Matches the .NET API response format.
    """
    refId: str = Field(..., description="Request reference ID")
    average: List[AverageResult] = Field(
        default_factory=list,
        description="Average classification scores across all detected boxes"
    )
    details: List[BoxDetail] = Field(
        default_factory=list,
        description="Per-box detection and classification details"
    )


# =============================================================================
# HEALTH/STATUS SCHEMAS
# =============================================================================

class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "ok"
    detection_model: Optional[str] = None
    classification_model: Optional[str] = None
    detection_loaded: bool = False
    classification_loaded: bool = False


class WakeUpResponse(BaseModel):
    """Wake up response."""
    message: str = "Wake up thành công!"
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class ErrorResponse(BaseModel):
    """Error response format."""
    message: str
    detail: Optional[str] = None


# =============================================================================
# CONFIGURATION SCHEMAS (for config endpoint)
# =============================================================================

class ConfigUpdate(BaseModel):
    """Configuration update request."""
    detection_confidence: Optional[float] = Field(
        None, 
        ge=0.0, 
        le=1.0,
        description="Detection confidence threshold (0.0-1.0)"
    )
    classification_min_score: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Minimum classification score (0.0-1.0)"
    )
    iou_threshold: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Detection IOU threshold (0.0-1.0)"
    )


class ConfigResponse(BaseModel):
    """Current configuration response."""
    detection_confidence: float
    classification_min_score: float
    iou_threshold: float
    exclude_classes: List[str]
