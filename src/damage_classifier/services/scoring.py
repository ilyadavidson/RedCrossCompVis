"""The steps for scoring one Kobo submission. The order they run in is in pipeline.py."""

from damage_classifier.domain.decision import decide
from damage_classifier.domain.models import DamageLabel, FlagReason, Prediction, Thresholds
from damage_classifier.domain.ports import Embedder, Kobo, Model

# Kobo's Validation status for "a person needs to look at this".
ON_HOLD = "validation_status_on_hold"


def find_photo_url(submission: dict) -> str | None:
    """URL of the submission's photo, or None if it has no photo."""
    attachments = submission.get("_attachments", [])
    if not attachments:
        return None
    # Kobo's "large" version is a 1280 px JPEG with the phone's rotation applied: no HEIC to
    # handle and a much smaller download than the original. Plenty for the image model.
    return attachments[0]["download_large_url"]


def predict_damage(photo: bytes, embedder: Embedder, model: Model) -> float:
    """Calibrated probability that the photo shows a damaged house."""
    embedding = embedder.embed([photo])
    return float(model.probability_damaged(embedding)[0])


def decide_with_quality(
    probability: float, quality_problem: FlagReason, thresholds: Thresholds
) -> tuple[DamageLabel, FlagReason]:
    label, flag_reason = decide(probability, thresholds)

    # A quality problem always sends the photo to a person, whatever the score.
    if quality_problem != FlagReason.NONE:
        return DamageLabel.NEEDS_REVIEW, quality_problem

    return label, flag_reason


def write_back(kobo: Kobo, prediction: Prediction) -> None:
    if prediction.probability_damaged is None:
        confidence = ""
    else:
        confidence = f"{prediction.probability_damaged:.2f}"

    kobo.write_results(
        prediction.submission_id,
        {
            "ai_damage": prediction.label.value,
            "ai_confidence": confidence,
            "ai_flag_reason": prediction.flag_reason.value,
            "ai_model_version": prediction.model_version,
        },
    )

    # Only "damaged" is decided automatically. Everything else needs a person: uncertain
    # cases, poor photos, and "likely not damaged" (a wrong "no" can deny someone aid).
    if prediction.label != DamageLabel.DAMAGED:
        kobo.set_validation_status(prediction.submission_id, ON_HOLD)
