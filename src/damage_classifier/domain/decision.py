from damage_classifier.domain.models import DamageLabel, FlagReason, Thresholds


def decide(probability_damaged: float, thresholds: Thresholds) -> tuple[DamageLabel, FlagReason]:
    """Map a calibrated probability to a label.

    Only "damaged" is decided automatically. "Likely not damaged" is still
    reviewed or spot-checked by a person, because a wrong "no" can deny aid.
    """
    if probability_damaged >= thresholds.damaged:
        return DamageLabel.DAMAGED, FlagReason.NONE
    if probability_damaged <= thresholds.not_damaged:
        return DamageLabel.LIKELY_NOT_DAMAGED, FlagReason.SPOT_CHECK
    return DamageLabel.NEEDS_REVIEW, FlagReason.LOW_CONFIDENCE
