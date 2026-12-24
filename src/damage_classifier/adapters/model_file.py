"""Save and load trained classifiers as files in the models/ folder."""

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV


@dataclass
class TrainedModel:
    version: str  # written to Kobo as ai_model_version
    embedding_model: str  # the image model the classifier was trained on, e.g. dinov2-base
    classifier: CalibratedClassifierCV
    # The Kobo reviews it was trained on (submission id -> damaged), so the nightly retraining
    # can tell whether there is anything new to learn.
    reviews: dict[int, bool] = field(default_factory=dict)

    def probability_damaged(self, embeddings: np.ndarray) -> np.ndarray:
        # predict_proba returns one column per class; column 1 is "damaged".
        return self.classifier.predict_proba(embeddings)[:, 1]


def save_model(model: TrainedModel, models_dir: Path) -> Path:
    models_dir.mkdir(exist_ok=True)
    path = models_dir / f"{model.version}.joblib"
    joblib.dump(model, path)
    return path


def newest_model_path(models_dir: Path) -> Path | None:
    # Versions start with a timestamp, so the last one alphabetically is the newest.
    paths = sorted(models_dir.glob("*.joblib"))
    if not paths:
        return None
    return paths[-1]


def load_latest_model(models_dir: Path) -> TrainedModel:
    path = newest_model_path(models_dir)
    if path is None:
        raise FileNotFoundError(
            f"No trained model in {models_dir}; run: python -m damage_classifier.pipeline build"
        )
    return joblib.load(path)
