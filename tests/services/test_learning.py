from damage_classifier.services.learning import APPROVED, label_from_review
from damage_classifier.services.training import is_fixed_test


def approved(ai_damage: str) -> dict:
    return {"ai_damage": ai_damage, "_validation_status": {"uid": APPROVED}}


def test_reviewer_correction_wins():
    submission = {**approved("damaged"), "human_damage": "not_damaged"}
    assert label_from_review(submission) == "not_damaged"


def test_approved_ai_label_is_used():
    assert label_from_review(approved("damaged")) == "damaged"
    assert label_from_review(approved("likely_not_damaged")) == "not_damaged"


def test_approved_needs_review_gives_no_label():
    assert label_from_review(approved("needs_review")) is None


def test_unreviewed_submission_gives_no_label():
    assert label_from_review({"ai_damage": "damaged"}) is None


def test_fixed_test_set_is_stable_and_about_one_in_five():
    paths = [f"photo_{i}.jpg" for i in range(1000)]
    test_paths = [path for path in paths if is_fixed_test(path)]

    assert 150 < len(test_paths) < 250
    assert test_paths == [path for path in paths if is_fixed_test(path)]
