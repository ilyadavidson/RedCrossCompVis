import pytest

from damage_classifier.domain.decision import decide
from damage_classifier.domain.models import DamageLabel, FlagReason, Thresholds


@pytest.mark.parametrize(
    ("p", "label", "reason"),
    [
        (0.95, DamageLabel.DAMAGED, FlagReason.NONE),
        (0.8, DamageLabel.DAMAGED, FlagReason.NONE),
        (0.5, DamageLabel.NEEDS_REVIEW, FlagReason.LOW_CONFIDENCE),
        (0.2, DamageLabel.LIKELY_NOT_DAMAGED, FlagReason.SPOT_CHECK),
        (0.01, DamageLabel.LIKELY_NOT_DAMAGED, FlagReason.SPOT_CHECK),
    ],
)
def test_decide(p, label, reason):
    assert decide(p, Thresholds()) == (label, reason)


def test_thresholds_must_be_ordered():
    with pytest.raises(ValueError):
        Thresholds(damaged=0.3, not_damaged=0.5)
