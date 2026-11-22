"""Score one Kobo submission: photo -> quality check -> model -> decision -> back into Kobo."""

import logging

from damage_classifier.domain.decision import decide
from damage_classifier.domain.models import DamageLabel, FlagReason, Prediction, Thresholds
from damage_classifier.domain.ports import Embedder, Kobo, Model
from damage_classifier.services.quality_check import QualityLimits, judge, measure, open_photo

logger = logging.getLogger(__name__)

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


def score_submission(
    submission: dict,
    kobo: Kobo,
    embedder: Embedder,
    model: Model,
    thresholds: Thresholds,
    limits: QualityLimits,
) -> Prediction:
    submission_id = submission["_id"]
    photo_url = find_photo_url(submission)

    if photo_url is None:
        prediction = Prediction(
            submission_id=submission_id,
            label=DamageLabel.NEEDS_REVIEW,
            probability_damaged=None,
            flag_reason=FlagReason.MISSING_PHOTO,
            model_version=model.version,
        )
    else:
        photo_bytes = kobo.download(photo_url)
        quality_problem = judge(measure(open_photo(photo_bytes)), limits)

        # Score every photo, also poor-quality ones: the score still helps the reviewer.
        probability = float(model.probability_damaged(embedder.embed([photo_bytes]))[0])
        label, flag_reason = decide(probability, thresholds)

        # A quality problem always sends the photo to a person, whatever the score.
        if quality_problem != FlagReason.NONE:
            label = DamageLabel.NEEDS_REVIEW
            flag_reason = quality_problem

        prediction = Prediction(
            submission_id=submission_id,
            label=label,
            probability_damaged=probability,
            flag_reason=flag_reason,
            model_version=model.version,
        )

    write_back(kobo, prediction)
    logger.info("Scored submission %s: %s", submission_id, prediction)
    return prediction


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
