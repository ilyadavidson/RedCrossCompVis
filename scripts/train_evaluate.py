"""Train the damage classifier on embeddings and evaluate it per event.

Leave-one-event-out: for each disaster event, train on all other events and test on this one.
That mimics the real situation: the model will always be used on a disaster it hasn't seen.

Usage:  .venv/bin/python scripts/train_evaluate.py data/crisismmd facebook/dinov2-base
Needs labels.csv and the model's embeddings in that folder (see compute_embeddings.py).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from compute_embeddings import embeddings_path
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from damage_classifier.domain.decision import decide
from damage_classifier.domain.models import DamageLabel, Thresholds

THRESHOLDS = Thresholds(damaged=0.8, not_damaged=0.2)


def train(embeddings: np.ndarray, is_damaged: np.ndarray) -> CalibratedClassifierCV:
    # class_weight="balanced": damaged photos far outnumber undamaged ones in our data.
    logistic_regression = LogisticRegression(max_iter=2000, class_weight="balanced")

    # Calibration makes a score of 0.8 mean "about 80% chance of damage".
    # Sigmoid (Platt) calibration is more stable than isotonic on a few thousand photos.
    classifier = CalibratedClassifierCV(logistic_regression, method="sigmoid", cv=5)
    classifier.fit(embeddings, is_damaged)
    return classifier


def evaluate(is_damaged: np.ndarray, p_damaged: np.ndarray) -> dict:
    decisions = np.array([decide(p, THRESHOLDS)[0] for p in p_damaged])
    auto_damaged = decisions == DamageLabel.DAMAGED
    needs_review = decisions == DamageLabel.NEEDS_REVIEW
    auto_not_damaged = decisions == DamageLabel.LIKELY_NOT_DAMAGED

    # The key number: damaged houses that end up in the "likely not damaged" band.
    missed_damage = (auto_not_damaged & is_damaged).sum() / is_damaged.sum()

    # How often "damaged" is right when the model is confident enough to decide on its own.
    if auto_damaged.any():
        precision_damaged = is_damaged[auto_damaged].mean()
    else:
        precision_damaged = np.nan

    return {
        "photos": len(is_damaged),
        "share_damaged": is_damaged.mean(),
        "auc": roc_auc_score(is_damaged, p_damaged),
        "brier": brier_score_loss(is_damaged, p_damaged),
        "auto_damaged": auto_damaged.mean(),
        "precision_damaged": precision_damaged,
        "needs_review": needs_review.mean(),
        "likely_not_damaged": auto_not_damaged.mean(),
        "missed_damage": missed_damage,
    }


def main(data_dir: Path, model_name: str) -> None:
    labels = pd.read_csv(data_dir / "labels.csv")
    saved = np.load(embeddings_path(data_dir, model_name))

    # The embeddings were saved in the same order as labels.csv; check that before trusting it.
    assert list(saved["image_path"]) == labels["image_path"].tolist()
    embeddings = saved["embedding"]
    is_damaged = (labels["label"] == "damaged").to_numpy()

    results = {}
    for event in sorted(labels["group"].unique()):
        is_test = (labels["group"] == event).to_numpy()

        # An event with only one class (e.g. only damaged photos) can't be scored with AUC.
        if len(set(is_damaged[is_test])) < 2:
            print(f"Skipping {event}: only one class in this event")
            continue

        classifier = train(embeddings[~is_test], is_damaged[~is_test])
        p_damaged = classifier.predict_proba(embeddings[is_test])[:, 1]
        results[event] = evaluate(is_damaged[is_test], p_damaged)

    # One summary number per metric, to compare models at a glance.
    results["(mean over events)"] = pd.DataFrame(results).T.mean().to_dict()

    # For comparison: a random split mixes all events in both training and test.
    # If this scores much better than the per-event rows, the difficulty is the shift
    # between disasters rather than the task itself.
    p_damaged = np.zeros(len(labels))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for train_rows, test_rows in folds.split(embeddings, is_damaged):
        classifier = train(embeddings[train_rows], is_damaged[train_rows])
        p_damaged[test_rows] = classifier.predict_proba(embeddings[test_rows])[:, 1]
    results["(random split, all events)"] = evaluate(is_damaged, p_damaged)

    table = pd.DataFrame(results).T
    print(f"\nModel: {model_name}")
    print(f"Thresholds: damaged >= {THRESHOLDS.damaged}, not damaged <= {THRESHOLDS.not_damaged}")
    print("Each event row: trained on all other events, tested on this one.\n")
    print(table.to_string(float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
