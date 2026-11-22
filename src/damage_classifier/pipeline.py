"""The whole project in one file. Read this first.

Three pipelines, each a short list of steps. Every step is a function in its own module;
follow the imports to see how a step works.

1. build_model         offline   labelled photos -> evaluation -> trained model
2. score_submission    live      runs for every new Kobo submission (via the webhook)
3. learn_from_reviews  nightly   reviews done in Kobo -> a better model, if it really is better

Run from the command line:
    python -m damage_classifier.pipeline evaluate data/crisismmd google/siglip2-base-patch16-224
    python -m damage_classifier.pipeline build    data/crisismmd google/siglip2-base-patch16-224
    python -m damage_classifier.pipeline learn    data/crisismmd
The live pipeline runs inside the API (make run), started by Kobo's webhook.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from damage_classifier.adapters.image_embedder import ImageEmbedder
from damage_classifier.adapters.kobo_client import KoboClient
from damage_classifier.adapters.model_file import load_latest_model, save_model
from damage_classifier.domain.models import DamageLabel, FlagReason, Prediction, Thresholds
from damage_classifier.domain.ports import Embedder, Kobo, Model
from damage_classifier.services.datasets import fixed_test_rows, is_damaged, load_labels
from damage_classifier.services.embeddings import embed_photos
from damage_classifier.services.evaluation import evaluate_per_event
from damage_classifier.services.learning import fetch_reviewed_photos, is_at_least_as_good
from damage_classifier.services.quality_check import QualityLimits, check_quality
from damage_classifier.services.scoring import (
    decide_with_quality,
    find_photo_url,
    predict_damage,
    write_back,
)
from damage_classifier.services.training import train_model
from damage_classifier.settings import get_settings

# ---------------------------------------------------------------------------------------------
# 1. Build a model (offline)
# ---------------------------------------------------------------------------------------------


def evaluate_model(data_dir: Path, embedding_model: str) -> pd.DataFrame:
    """How well would this image model work on a disaster it hasn't seen? Saves nothing."""
    # 1. The labelled photos (labels.csv: image_path, label, group)
    labels = load_labels(data_dir)

    # 2. Each photo -> an embedding, by a frozen foundation model (cached after the first run)
    embeddings = embed_photos(labels, data_dir, embedding_model)

    # 3. Train on all events but one, test on that one; repeat for every event
    return evaluate_per_event(labels, embeddings, thresholds_from_settings())


def build_model(data_dir: Path, embedding_model: str) -> Path:
    """Train the classifier the service will use, and save it in models/."""
    # 1. The labelled photos
    labels = load_labels(data_dir)

    # 2. Each photo -> an embedding (cached)
    embeddings = embed_photos(labels, data_dir, embedding_model)

    # 3. Leave out the fixed test set, so later model versions can be compared on it
    is_test = fixed_test_rows(labels)

    # 4. Train a calibrated logistic regression on the embeddings
    model = train_model(
        embeddings[~is_test], is_damaged(labels)[~is_test], embedding_model, name=data_dir.name
    )

    # 5. Save it; the service loads the newest model when it starts
    return save_model(model, get_settings().models_dir)


# ---------------------------------------------------------------------------------------------
# 2. Score one submission (live, for every new Kobo submission)
# ---------------------------------------------------------------------------------------------


def score_submission(
    submission: dict,
    kobo: Kobo,
    embedder: Embedder,
    model: Model,
    thresholds: Thresholds,
    limits: QualityLimits,
) -> Prediction:
    """Runs in the background after Kobo's webhook calls POST /webhook/kobo."""
    # 1. Get the photo (Kobo's 1280 px JPEG)
    photo_url = find_photo_url(submission)

    if photo_url is None:
        label, probability, flag_reason = DamageLabel.NEEDS_REVIEW, None, FlagReason.MISSING_PHOTO
    else:
        photo = kobo.download(photo_url)

        # 2. Quality check: too blurry, dark, bright, flat or small to judge?
        quality_problem = check_quality(photo, limits)

        # 3. Photo -> embedding -> calibrated probability of damage
        probability = predict_damage(photo, embedder, model)

        # 4. Decide: damaged / needs review / likely not damaged (poor photos always to review)
        label, flag_reason = decide_with_quality(probability, quality_problem, thresholds)

    prediction = Prediction(
        submission_id=submission["_id"],
        label=label,
        probability_damaged=probability,
        flag_reason=flag_reason,
        model_version=model.version,
    )

    # 5. Write the result into Kobo; anything but "damaged" goes On Hold for a person
    write_back(kobo, prediction)
    return prediction


# ---------------------------------------------------------------------------------------------
# 3. Learn from reviews (nightly; Kobo's webhook does not fire on reviews)
# ---------------------------------------------------------------------------------------------


def learn_from_reviews(data_dir: Path) -> Path | None:
    """Retrain with the reviews done in Kobo. Keeps the new model only if it is at least as good.

    Returns the path of the new model, or None if the current model was kept.
    """
    settings = get_settings()
    current = load_latest_model(settings.models_dir)

    # 1. The base data the current model was built on, and its embeddings (cached)
    labels = load_labels(data_dir)
    embeddings = embed_photos(labels, data_dir, current.embedding_model)
    damaged = is_damaged(labels)
    is_test = fixed_test_rows(labels)

    # 2. Submissions a person reviewed in Kobo become new labelled photos
    kobo = KoboClient(
        settings.kobo_url, settings.kobo_token.get_secret_value(), settings.kobo_asset_uid
    )
    reviewed_photos, reviewed_damaged = fetch_reviewed_photos(kobo)
    print(f"{len(reviewed_photos)} reviewed submissions in Kobo")
    if not reviewed_photos:
        return None

    # 3. Embed the reviewed photos with the same image model
    reviewed_embeddings = ImageEmbedder(current.embedding_model).embed(reviewed_photos)

    # 4. Train a new model ("challenger") on the base training photos + the reviews
    challenger = train_model(
        np.concatenate([embeddings[~is_test], reviewed_embeddings]),
        np.concatenate([damaged[~is_test], reviewed_damaged]),
        current.embedding_model,
        name=f"{data_dir.name}+kobo",
    )

    # 5. Keep it only if it scores at least as well as the current model on the fixed test set
    if is_at_least_as_good(challenger, current, embeddings[is_test], damaged[is_test]):
        return save_model(challenger, settings.models_dir)
    return None


# ---------------------------------------------------------------------------------------------
# Helpers and command line
# ---------------------------------------------------------------------------------------------


def thresholds_from_settings() -> Thresholds:
    settings = get_settings()
    return Thresholds(
        damaged=settings.threshold_damaged,
        not_damaged=settings.threshold_not_damaged,
    )


def main(command: str, args: list[str]) -> None:
    if command == "evaluate":
        data_dir, embedding_model = Path(args[0]), args[1]
        report = evaluate_model(data_dir, embedding_model)
        print(report.to_string(float_format=lambda x: f"{x:.2f}"))

    elif command == "build":
        data_dir, embedding_model = Path(args[0]), args[1]
        print(f"Saved {build_model(data_dir, embedding_model)}")

    elif command == "learn":
        new_model = learn_from_reviews(Path(args[0]))
        print(f"Saved {new_model}" if new_model else "Kept the current model")

    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
