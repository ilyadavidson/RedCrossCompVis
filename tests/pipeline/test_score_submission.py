from fakes import FakeKobo, dark_photo, fake_services, good_photo, submission

from damage_classifier.domain.models import DamageLabel, FlagReason
from damage_classifier.pipeline import score_submission
from damage_classifier.services.scoring import ON_HOLD


def score(kobo: FakeKobo, probability: float, with_photo: bool = True):
    services = fake_services(kobo, probability)
    return score_submission(
        submission(with_photo=with_photo),
        services.kobo,
        services.embedder,
        services.model,
        services.thresholds,
        services.limits,
    )


def test_confident_damage_is_written_without_review():
    kobo = FakeKobo(good_photo())
    prediction = score(kobo, probability=0.93)

    assert prediction.label == DamageLabel.DAMAGED
    assert kobo.written[1] == {
        "ai_damage": "damaged",
        "ai_confidence": "0.93",
        "ai_flag_reason": "none",
        "ai_model_version": "test-model",
    }
    assert 1 not in kobo.validation_status


def test_uncertain_photo_is_put_on_hold():
    kobo = FakeKobo(good_photo())
    prediction = score(kobo, probability=0.5)

    assert prediction.label == DamageLabel.NEEDS_REVIEW
    assert kobo.validation_status[1] == ON_HOLD


def test_likely_not_damaged_is_still_put_on_hold():
    kobo = FakeKobo(good_photo())
    prediction = score(kobo, probability=0.05)

    assert prediction.label == DamageLabel.LIKELY_NOT_DAMAGED
    assert kobo.validation_status[1] == ON_HOLD


def test_dark_photo_goes_to_review_even_with_a_confident_score():
    kobo = FakeKobo(dark_photo())
    prediction = score(kobo, probability=0.95)

    assert prediction.label == DamageLabel.NEEDS_REVIEW
    assert prediction.flag_reason == FlagReason.TOO_DARK
    assert kobo.written[1]["ai_confidence"] == "0.95"
    assert kobo.validation_status[1] == ON_HOLD


def test_submission_without_photo_goes_to_review():
    kobo = FakeKobo(good_photo())
    prediction = score(kobo, probability=0.95, with_photo=False)

    assert prediction.flag_reason == FlagReason.MISSING_PHOTO
    assert kobo.written[1]["ai_confidence"] == ""
    assert kobo.validation_status[1] == ON_HOLD
