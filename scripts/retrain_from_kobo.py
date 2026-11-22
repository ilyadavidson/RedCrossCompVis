"""Retrain the classifier with reviews done in Kobo, and keep it only if it is at least as good.

1. Base data: the dataset the current model was trained on (labels.csv + embeddings).
2. Kobo: every submission a person reviewed becomes a labelled example (see learning.py).
3. Train a new model ("challenger") on the base training photos plus the Kobo examples.
4. Compare the challenger with the current model on the fixed test set.
5. Save the challenger only if it scores at least as well. The service uses it after a restart.

Usage:  .venv/bin/python scripts/retrain_from_kobo.py data/crisismmd
Meant to run on a schedule (e.g. nightly): Kobo's webhook does not fire on reviews.
"""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from compute_embeddings import embeddings_path
from sklearn.metrics import brier_score_loss, roc_auc_score

from damage_classifier.adapters.image_embedder import ImageEmbedder
from damage_classifier.adapters.kobo_client import KoboClient
from damage_classifier.adapters.model_file import TrainedModel, load_latest_model, save_model
from damage_classifier.services.learning import label_from_review
from damage_classifier.services.scoring import find_photo_url
from damage_classifier.services.training import is_fixed_test, train_classifier
from damage_classifier.settings import get_settings

# The challenger may score this much lower and still count as "as good" (random variation).
TOLERANCE = 0.005


def scores(model: TrainedModel, embeddings: np.ndarray, is_damaged: np.ndarray) -> dict:
    p_damaged = model.probability_damaged(embeddings)
    return {
        "auc": roc_auc_score(is_damaged, p_damaged),  # higher is better
        "brier": brier_score_loss(is_damaged, p_damaged),  # lower is better
    }


def main(data_dir: Path) -> None:
    settings = get_settings()
    current = load_latest_model(settings.models_dir)
    print(f"Current model: {current.version}")

    # 1. Base data, split into training photos and the fixed test set.
    labels = pd.read_csv(data_dir / "labels.csv")
    saved = np.load(embeddings_path(data_dir, current.embedding_model))
    assert list(saved["image_path"]) == labels["image_path"].tolist()

    base_embeddings = saved["embedding"]
    base_is_damaged = (labels["label"] == "damaged").to_numpy()
    is_test = labels["image_path"].map(is_fixed_test).to_numpy()

    # 2. Reviewed submissions from Kobo.
    kobo = KoboClient(
        settings.kobo_url, settings.kobo_token.get_secret_value(), settings.kobo_asset_uid
    )
    reviewed = []
    for submission in kobo.get_submissions():
        label = label_from_review(submission)
        photo_url = find_photo_url(submission)
        if label is not None and photo_url is not None:
            reviewed.append((photo_url, label))

    print(f"{len(reviewed)} reviewed submissions in Kobo")
    if not reviewed:
        print("Nothing new to learn from; keeping the current model.")
        return

    # Embed the reviewed photos with the same image model as the base data.
    # A few hundred photos take a minute or two; cache them if this grows.
    embedder = ImageEmbedder(current.embedding_model)
    kobo_embeddings = embedder.embed([kobo.download(url) for url, _ in reviewed])
    kobo_is_damaged = np.array([label == "damaged" for _, label in reviewed])

    # 3. Train the challenger on base training photos + Kobo examples.
    train_embeddings = np.concatenate([base_embeddings[~is_test], kobo_embeddings])
    train_is_damaged = np.concatenate([base_is_damaged[~is_test], kobo_is_damaged])
    timestamp = datetime.now().strftime("%Y-%m-%dT%H%M")
    challenger = TrainedModel(
        version=f"{timestamp}-{data_dir.name}+kobo-{current.embedding_model.split('/')[-1]}",
        embedding_model=current.embedding_model,
        classifier=train_classifier(train_embeddings, train_is_damaged),
    )

    # 4. Compare both models on the same fixed test set.
    test_embeddings = base_embeddings[is_test]
    test_is_damaged = base_is_damaged[is_test]
    current_scores = scores(current, test_embeddings, test_is_damaged)
    challenger_scores = scores(challenger, test_embeddings, test_is_damaged)
    print(f"Current:    {current_scores}")
    print(f"Challenger: {challenger_scores}")

    # 5. Keep the challenger only if it is at least as good on both measures.
    auc_ok = challenger_scores["auc"] >= current_scores["auc"] - TOLERANCE
    brier_ok = challenger_scores["brier"] <= current_scores["brier"] + TOLERANCE
    if auc_ok and brier_ok:
        path = save_model(challenger, settings.models_dir)
        print(f"Challenger is at least as good; saved {path}")
    else:
        print("Challenger is worse; keeping the current model.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
