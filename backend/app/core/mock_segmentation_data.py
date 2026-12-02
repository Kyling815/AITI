"""Mock-only contracts; do not widen the production/legacy taxonomy."""

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.app.core.segmentation_data import SegmentationTaxonomy
from backend.app.services.mock_dataset_audit import CLASSES


class MockSegmentationTaxonomy(SegmentationTaxonomy):
    classes: tuple[str, ...] = CLASSES

    @model_validator(mode='after')
    def valid_subset(self):
        # Override the legacy-name validator only in this explicitly scoped type.
        if self.classes != CLASSES or self.ignore_index is not None:
            raise ValueError('Mock taxonomy must be exactly the audited nine classes, without an ignore id')
        return self


class MockPreprocessingConfig(BaseModel):
    image_size: int = Field(default=256, strict=True)
    seed: int = Field(default=42, ge=0, lt=2**32, strict=True)
    train_augmentation: bool = Field(default=True, strict=True)
    horizontal_flip_probability: float = Field(default=0.5, ge=0, le=1)
    rotation_degrees: float = Field(default=3.0, ge=0, le=5)
    max_scale: float = Field(default=1.05, ge=1, le=1.1)
    brightness_delta: float = Field(default=0.08, ge=0, le=0.15)
    contrast_delta: float = Field(default=0.08, ge=0, le=0.15)
    noise_std: float = Field(default=0.01, ge=0, le=0.02)  # Relative to [0,1].
    min_foreground_retention: float = Field(default=0.9, ge=0.8, le=1)
    model_config = ConfigDict(extra='forbid', frozen=True, allow_inf_nan=False)

    @field_validator('image_size')
    @classmethod
    def supported_size(cls, value):
        if value not in (256, 512):
            raise ValueError('Start with 256; only optional 512 is supported')
        return value
