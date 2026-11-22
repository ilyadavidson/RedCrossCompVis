"""Turn reviews done in Kobo into new training labels."""

APPROVED = "validation_status_approved"

# What the AI's own label means when a reviewer approves it without a correction.
AI_LABEL_TO_LABEL = {
    "damaged": "damaged",
    "likely_not_damaged": "not_damaged",
}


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
