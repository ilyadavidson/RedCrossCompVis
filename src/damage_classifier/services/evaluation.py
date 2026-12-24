"""Measure how well the classifier works, the way it will be used: on a disaster it hasn't seen."""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from damage_classifier.domain.decision import decide
from damage_classifier.domain.models import DamageLabel, Thresholds
from damage_classifier.services.datasets import is_damaged
from damage_classifier.services.training import train_classifier


def evaluate_per_event(
    labels: pd.DataFrame, embeddings: np.ndarray, thresholds: Thresholds
) -> pd.DataFrame:
    """One row of scores per event, a mean over events and, for comparison, a random split.

    If the random split scores much better, the difficulty is the shift between disasters
    rather than the task itself.
    """
    results = leave_one_event_out(labels, embeddings, thresholds)

    # One summary number per metric, to compare image models at a glance.
    results["(mean over events)"] = pd.DataFrame(results).T.mean().to_dict()

    results["(random split, all events)"] = random_split(labels, embeddings, thresholds)
    return pd.DataFrame(results).T


def leave_one_event_out(
    labels: pd.DataFrame, embeddings: np.ndarray, thresholds: Thresholds
) -> dict[str, dict]:
    """For each event: train on all other events, test on this one."""
    damaged = is_damaged(labels)
    results = {}

    for event in sorted(labels["group"].unique()):
        is_test = (labels["group"] == event).to_numpy()

        # An event with only one class (e.g. only damaged photos) can't be scored with AUC.
        if len(set(damaged[is_test])) < 2:
            continue

        classifier = train_classifier(embeddings[~is_test], damaged[~is_test])
        p_damaged = classifier.predict_proba(embeddings[is_test])[:, 1]
        results[event] = scores(damaged[is_test], p_damaged, thresholds)

    return results


def random_split(labels: pd.DataFrame, embeddings: np.ndarray, thresholds: Thresholds) -> dict:
    """Five-fold cross-validation over all photos, with every event mixed into training."""
    damaged = is_damaged(labels)
    p_damaged = np.zeros(len(labels))

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for train_rows, test_rows in folds.split(embeddings, damaged):
        classifier = train_classifier(embeddings[train_rows], damaged[train_rows])
        p_damaged[test_rows] = classifier.predict_proba(embeddings[test_rows])[:, 1]

    return scores(damaged, p_damaged, thresholds)


def scores(is_damaged: np.ndarray, p_damaged: np.ndarray, thresholds: Thresholds) -> dict:
    decisions = np.array([decide(p, thresholds)[0] for p in p_damaged])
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
        "auc": roc_auc_score(is_damaged, p_damaged),  # 0.5 = guessing, 1 = perfect
        "brier": brier_score_loss(is_damaged, p_damaged),  # calibration error, lower is better
        "auto_damaged": auto_damaged.mean(),
        "precision_damaged": precision_damaged,
        "needs_review": needs_review.mean(),
        "likely_not_damaged": auto_not_damaged.mean(),
        "missed_damage": missed_damage,
    }
