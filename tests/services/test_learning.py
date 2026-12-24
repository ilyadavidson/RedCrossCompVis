from fakes import FakeKobo, good_photo, submission

from damage_classifier.adapters.model_file import TrainedModel
from damage_classifier.services.learning import (
    APPROVED,
    fetch_reviews,
    has_new_reviews,
    label_from_review,
    review_labels,
)
from damage_classifier.services.training import is_fixed_test


def test_only_reviewed_submissions_with_a_photo_are_fetched():
    corrected = {**submission(1), "human_damage": "not_damaged"}
    confirmed = {**submission(2), **approved("damaged")}
    not_reviewed = submission(3)
    no_photo = {**submission(4, with_photo=False), "human_damage": "damaged"}
    kobo = FakeKobo(good_photo(), [corrected, confirmed, not_reviewed, no_photo])

    reviews = fetch_reviews(kobo)

    assert review_labels(reviews) == {1: False, 2: True}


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


def model_trained_on(reviews: dict[int, bool]) -> TrainedModel:
    return TrainedModel(version="v", embedding_model="m", classifier=None, reviews=reviews)


def test_new_or_changed_reviews_are_something_to_learn():
    kobo = FakeKobo(good_photo(), [{**submission(1), "human_damage": "damaged"}])
    reviews = fetch_reviews(kobo)

    assert has_new_reviews(reviews, model_trained_on({}))
    assert has_new_reviews(reviews, model_trained_on({1: False}))  # reviewer changed their mind
    assert not has_new_reviews(reviews, model_trained_on({1: True}))


def test_no_reviews_is_nothing_to_learn():
    assert not has_new_reviews([], model_trained_on({}))
