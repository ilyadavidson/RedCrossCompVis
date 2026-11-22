import numpy as np
from PIL import Image, ImageFilter

from damage_classifier.domain.models import FlagReason
from damage_classifier.services.quality_check import (
    QualityLimits,
    judge,
    measure,
    perceptual_hash,
)


def noisy_photo(seed: int = 0) -> Image.Image:
    """Random noise: sharp, mid-grey on average, high contrast."""
    pixels = np.random.default_rng(seed).integers(0, 256, (600, 800, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def test_sharp_photo_passes():
    assert judge(measure(noisy_photo()), QualityLimits()) == FlagReason.NONE


def test_black_photo_is_too_dark():
    black = Image.new("RGB", (800, 600), "black")
    assert judge(measure(black), QualityLimits()) == FlagReason.TOO_DARK


def test_small_photo_is_low_resolution():
    small = noisy_photo().resize((200, 150))
    assert judge(measure(small), QualityLimits()) == FlagReason.LOW_RESOLUTION


def test_blurred_photo_scores_lower_on_blur():
    photo = noisy_photo()
    blurred = photo.filter(ImageFilter.GaussianBlur(5))
    assert measure(blurred).blur < measure(photo).blur


def test_resized_photo_has_nearly_the_same_hash():
    photo = noisy_photo()
    resized = photo.resize((400, 300))
    other = noisy_photo(seed=1)

    assert perceptual_hash(photo) - perceptual_hash(resized) <= 4
    assert perceptual_hash(photo) - perceptual_hash(other) > 4
