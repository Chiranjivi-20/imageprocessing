"""Purpose: Defines the Pydantic configuration model for anonymization settings such as shader mode, detection toggles, and tracking parameters."""
from typing import Literal
from pydantic import BaseModel, Field

Shader = Literal["pixelate", "inpaint", "outline", "solid"]


class AnonymizerConfig(BaseModel):
    shader: Shader = "pixelate"
    blocks: int = Field(12, ge=2, le=64, description="Mosaic resolution (blocks across the short side)")
    detect_faces: bool = True
    detect_documents: bool = True
    detect_plates: bool = False
    detect_interval: int = Field(10, ge=1, le=60, description="Run detection every N frames")
    smoothing: float = Field(0.6, ge=0.0, le=0.95, description="EMA weight on previous box")
    padding: float = Field(0.08, ge=0.0, le=0.5, description="Grow boxes by this fraction")
    min_area_ratio: float = Field(0.005, ge=0.001, le=0.5, description="Min document area / frame area")
    show_borders: bool = True
    jpeg_quality: int = Field(75, ge=30, le=95)
