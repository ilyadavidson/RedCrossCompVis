"""Train the damage classifier on a dataset and save it for the service.

Trains on all photos except the fixed test set, which retrain_from_kobo.py uses to compare
model versions.

Usage:  .venv/bin/python scripts/train_model.py data/crisismmd google/siglip2-base-patch16-224
Needs labels.csv and that model's embeddings (see compute_embeddings.py).
Output: models/<version>.joblib, picked up by the service on its next start.
"""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from compute_embeddings import embeddings_path

from damage_classifier.adapters.model_file import TrainedModel, save_model
from damage_classifier.services.training import is_fixed_test, train_classifier
from damage_classifier.settings import get_settings


def main(data_dir: Path, embedding_model: str) -> None:
    labels = pd.read_csv(data_dir / "labels.csv")
    saved = np.load(embeddings_path(data_dir, embedding_model))
    assert list(saved["image_path"]) == labels["image_path"].tolist()

    is_damaged = (labels["label"] == "damaged").to_numpy()
    is_test = labels["image_path"].map(is_fixed_test).to_numpy()
    classifier = train_classifier(saved["embedding"][~is_test], is_damaged[~is_test])

    # e.g. "2026-11-22T1730-crisismmd-siglip2-base-patch16-224"
    timestamp = datetime.now().strftime("%Y-%m-%dT%H%M")
    version = f"{timestamp}-{data_dir.name}-{embedding_model.split('/')[-1]}"

    model = TrainedModel(version=version, embedding_model=embedding_model, classifier=classifier)
    path = save_model(model, get_settings().models_dir)
    print(f"Trained on {(~is_test).sum()} photos ({is_test.sum()} kept as test set); saved {path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
