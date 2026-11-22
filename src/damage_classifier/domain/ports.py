"""Interfaces the domain depends on. Adapters (Kobo, DINOv2, sklearn, Blob) implement these."""

from collections.abc import Sequence
from typing import Protocol

import numpy.typing as npt

from damage_classifier.domain.models import Prediction


class ImageSource(Protocol):
    def get_image(self, submission_id: int) -> bytes: ...


class Embedder(Protocol):
    name: str

    def embed(self, images: Sequence[bytes]) -> npt.NDArray: ...


class Classifier(Protocol):
    version: str

    def predict_proba(self, embeddings: npt.NDArray) -> npt.NDArray:
        """Calibrated probability of 'damaged' for each embedding."""
        ...


class ResultSink(Protocol):
    def write(self, predictions: Sequence[Prediction]) -> None: ...
