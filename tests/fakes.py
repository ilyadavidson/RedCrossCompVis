"""Stand-ins for Kobo, the image model and the classifier, so tests run offline and fast."""

import io
from pathlib import Path

import numpy as np
from PIL import Image

from damage_classifier.api.dependencies import Services
from damage_classifier.domain.models import Thresholds
from damage_classifier.services.quality_check import QualityLimits
from damage_classifier.settings import Settings

PHOTO_URL = "https://kobo.example/photo/large/"


def jpeg_bytes(photo: Image.Image) -> bytes:
    buffer = io.BytesIO()
    photo.save(buffer, format="JPEG")
    return buffer.getvalue()


def good_photo() -> bytes:
    """Random noise: sharp, well exposed, high contrast; passes the quality check."""
    pixels = np.random.default_rng(0).integers(0, 256, (960, 1280, 3), dtype=np.uint8)
    return jpeg_bytes(Image.fromarray(pixels))


def dark_photo() -> bytes:
    return jpeg_bytes(Image.new("RGB", (1280, 960), "black"))


def submission(submission_id: int = 1, with_photo: bool = True) -> dict:
    attachments = [{"download_large_url": PHOTO_URL}] if with_photo else []
    return {"_id": submission_id, "_attachments": attachments}


class FakeKobo:
    def __init__(self, photo: bytes, submissions: list[dict] | None = None):
        self.photo = photo
        self.submissions = submissions or []
        self.written: dict[int, dict[str, str]] = {}
        self.validation_status: dict[int, str] = {}

    def get_submissions(self) -> list[dict]:
        return self.submissions

    def download(self, url: str) -> bytes:
        assert url == PHOTO_URL
        return self.photo

    def write_results(self, submission_id: int, fields: dict[str, str]) -> None:
        self.written[submission_id] = fields

    def set_validation_status(self, submission_id: int, status: str) -> None:
        self.validation_status[submission_id] = status


class FakeEmbedder:
    def embed(self, images):
        return np.zeros((len(images), 4))


class FakeModel:
    """Always returns the same probability of damage."""

    version = "test-model"
    embedding_model = "fake-image-model"

    def __init__(self, probability: float):
        self.probability = probability

    def probability_damaged(self, embeddings):
        return np.full(len(embeddings), self.probability)


def fake_services(kobo: FakeKobo, probability: float = 0.9) -> Services:
    return Services(
        # An empty models folder, so the service keeps using the fake model.
        settings=Settings(webhook_api_key="secret", models_dir=Path("no-models"), _env_file=None),
        kobo=kobo,
        embedder=FakeEmbedder(),
        model=FakeModel(probability),
        thresholds=Thresholds(),
        limits=QualityLimits(),
    )
