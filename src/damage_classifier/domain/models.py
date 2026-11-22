"""Core domain types. Pure Python: no FastAPI, Kobo or torch imports here."""

from dataclasses import dataclass
from enum import StrEnum


class DamageLabel(StrEnum):
    DAMAGED = "damaged"
    LIKELY_NOT_DAMAGED = "likely_not_damaged"
    NEEDS_REVIEW = "needs_review"


class FlagReason(StrEnum):
    """Why a photo needs a human look. Written to Kobo as ai_flag_reason."""

    NONE = "none"
    LOW_CONFIDENCE = "low_confidence"
    SPOT_CHECK = "spot_check"

    # From the quality check
    MISSING_PHOTO = "missing_photo"
    LOW_RESOLUTION = "low_resolution"
    TOO_DARK = "too_dark"
    TOO_BRIGHT = "too_bright"
    LOW_CONTRAST = "low_contrast"
    BLURRY = "blurry"


@dataclass(frozen=True)
class Thresholds:
    damaged: float = 0.8
    not_damaged: float = 0.2

    def __post_init__(self) -> None:
        if not 0.0 <= self.not_damaged < self.damaged <= 1.0:
            raise ValueError("Expected 0 <= not_damaged < damaged <= 1")


@dataclass(frozen=True)
class Prediction:
    submission_id: int
    label: DamageLabel
    probability_damaged: float | None
    flag_reason: FlagReason
    model_version: str
