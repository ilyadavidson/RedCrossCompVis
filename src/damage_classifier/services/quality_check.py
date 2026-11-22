"""Photo quality check: catch photos that are too blurry, dark, bright, small or flat to judge.

Measuring and judging are separate steps, so the limits can be tuned on real data:
measure every photo, look at the worst ones per metric, then set the limits (see
scripts/quality_report.py).
"""

import io
from dataclasses import dataclass

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps

from damage_classifier.domain.models import FlagReason

# Large photos are shrunk to this width before measuring, so blur scores are comparable
# between a 1280 px Kobo photo and a 5000 px original.
MEASURE_WIDTH = 800


@dataclass(frozen=True)
class QualityMetrics:
    short_side: int  # pixels, of the original photo
    blur: float  # variance of the Laplacian: low = blurry
    brightness: float  # mean grey value, 0 (black) to 255 (white)
    dark_fraction: float  # share of nearly black pixels
    bright_fraction: float  # share of nearly white pixels
    contrast: float  # standard deviation of grey values: low = flat / washed out


@dataclass(frozen=True)
class QualityLimits:
    # Starting values; tune them with scripts/quality_report.py on real photos.
    min_short_side: int = 300
    min_blur: float = 50.0
    max_dark_fraction: float = 0.6
    max_bright_fraction: float = 0.6
    min_contrast: float = 20.0


def check_quality(photo: bytes, limits: QualityLimits) -> FlagReason:
    """The photo's quality problem, or FlagReason.NONE if it is fine."""
    return judge(measure(open_photo(photo)), limits)


def open_photo(image_bytes: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(image_bytes))
    # Phone photos often store their rotation in EXIF instead of in the pixels.
    return ImageOps.exif_transpose(image).convert("RGB")


def measure(photo: Image.Image) -> QualityMetrics:
    grey = np.array(photo.convert("L"))

    # Only shrink, never enlarge: enlarging a small photo makes it look blurry, which would
    # mix up "blurry" with "low resolution" (a separate check).
    width = grey.shape[1]
    if width > MEASURE_WIDTH:
        new_height = round(grey.shape[0] * MEASURE_WIDTH / width)
        grey = cv2.resize(grey, (MEASURE_WIDTH, new_height))

    return QualityMetrics(
        short_side=min(photo.size),
        blur=float(cv2.Laplacian(grey, cv2.CV_64F).var()),
        brightness=float(grey.mean()),
        dark_fraction=float((grey < 20).mean()),
        bright_fraction=float((grey > 235).mean()),
        contrast=float(grey.std()),
    )


def judge(metrics: QualityMetrics, limits: QualityLimits) -> FlagReason:
    """Return the first quality problem found, or FlagReason.NONE if the photo is fine."""
    if metrics.short_side < limits.min_short_side:
        return FlagReason.LOW_RESOLUTION
    if metrics.dark_fraction > limits.max_dark_fraction:
        return FlagReason.TOO_DARK
    if metrics.bright_fraction > limits.max_bright_fraction:
        return FlagReason.TOO_BRIGHT
    if metrics.contrast < limits.min_contrast:
        return FlagReason.LOW_CONTRAST
    if metrics.blur < limits.min_blur:
        return FlagReason.BLURRY
    return FlagReason.NONE


def perceptual_hash(photo: Image.Image) -> imagehash.ImageHash:
    """A fingerprint that stays almost the same when a photo is resized or re-compressed.

    Two hashes that differ in only a few bits (hash_a - hash_b <= 4) are very likely
    the same photo, e.g. one photo submitted for two households.
    """
    return imagehash.phash(photo)
