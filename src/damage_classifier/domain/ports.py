"""Interfaces the scoring service depends on. The real versions live in adapters/;
tests use simple fakes instead, so they run without Kobo or an image model."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class Kobo(Protocol):
    def get_submissions(self) -> list[dict]: ...

    def download(self, url: str) -> bytes: ...

    def write_results(self, submission_id: int, fields: dict[str, str]) -> None: ...

    def set_validation_status(self, submission_id: int, status: str) -> None: ...


class Embedder(Protocol):
    def embed(self, images: Sequence[bytes]) -> np.ndarray: ...


class Model(Protocol):
    version: str
    embedding_model: str  # the image model the classifier was trained on

    def probability_damaged(self, embeddings: np.ndarray) -> np.ndarray: ...
