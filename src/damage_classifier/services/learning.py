"""Learn from reviews done in Kobo: turn them into labels, and compare model versions."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from damage_classifier.domain.ports import Kobo, Model
from damage_classifier.services.scoring import find_photo_url

APPROVED = "validation_status_approved"

# What the AI's own label means when a reviewer approves it without a correction.
AI_LABEL_TO_LABEL = {
    "damaged": "damaged",
    "likely_not_damaged": "not_damaged",
}

# A new model may score this much lower and still count as "as good" (random variation).
TOLERANCE = 0.005


@dataclass
class Review:
    submission_id: int
    photo_url: str
    damaged: bool


def fetch_reviews(kobo: Kobo) -> list[Review]:
    """Every submission with a photo that a person reviewed in Kobo."""
    reviews = []
    for submission in kobo.get_submissions():
        label = label_from_review(submission)
        photo_url = find_photo_url(submission)
        if label is None or photo_url is None:
            continue
        reviews.append(Review(submission["_id"], photo_url, damaged=label == "damaged"))
    return reviews


def review_labels(reviews: list[Review]) -> dict[int, bool]:
    """Submission id -> damaged. Stored with each model to see whether reviews have changed."""
    return {review.submission_id: review.damaged for review in reviews}


def label_from_review(submission: dict) -> str | None:
    """The label a person gave this submission, or None if there is no usable review.

    - A value in human_damage is the reviewer's correction, and always wins.
    - "Approved" without a correction means the reviewer agrees with the AI's label.
    - Anything else (not reviewed, on hold, not approved without a correction, or an approved
      "needs_review" that doesn't say which way) gives no label.
    """
    human_label = submission.get("human_damage")
    if human_label in ("damaged", "not_damaged"):
        return human_label

    validation_status = submission.get("_validation_status", {}).get("uid")
    if validation_status == APPROVED:
        return AI_LABEL_TO_LABEL.get(submission.get("ai_damage"))

    return None


def is_at_least_as_good(
    challenger: Model, current: Model, test_embeddings: np.ndarray, test_is_damaged: np.ndarray
) -> bool:
    """Compare two models on the same fixed test set, on separation (AUC) and calibration."""
    challenger_scores = model_scores(challenger, test_embeddings, test_is_damaged)
    current_scores = model_scores(current, test_embeddings, test_is_damaged)
    print(f"  current:    {current_scores}")
    print(f"  challenger: {challenger_scores}")

    auc_ok = challenger_scores["auc"] >= current_scores["auc"] - TOLERANCE
    brier_ok = challenger_scores["brier"] <= current_scores["brier"] + TOLERANCE
    return auc_ok and brier_ok


def model_scores(model: Model, embeddings: np.ndarray, is_damaged: np.ndarray) -> dict:
    p_damaged = model.probability_damaged(embeddings)
    return {
        "auc": round(roc_auc_score(is_damaged, p_damaged), 4),  # higher is better
        "brier": round(brier_score_loss(is_damaged, p_damaged), 4),  # lower is better
    }
