"""Everything the API needs, built once at startup (loading the image model takes seconds)."""

from dataclasses import dataclass

from damage_classifier.adapters.image_embedder import ImageEmbedder
from damage_classifier.adapters.kobo_client import KoboClient
from damage_classifier.adapters.model_file import load_latest_model
from damage_classifier.domain.models import Thresholds
from damage_classifier.domain.ports import Embedder, Kobo, Model
from damage_classifier.services.quality_check import QualityLimits
from damage_classifier.settings import Settings


@dataclass
class Services:
    settings: Settings
    kobo: Kobo
    embedder: Embedder
    model: Model
    thresholds: Thresholds
    limits: QualityLimits


def build_services(settings: Settings) -> Services:
    model = load_latest_model(settings.models_dir)

    return Services(
        settings=settings,
        kobo=KoboClient(
            settings.kobo_url,
            settings.kobo_token.get_secret_value(),
            settings.kobo_asset_uid,
        ),
        # Always embed with the same image model the classifier was trained on.
        embedder=ImageEmbedder(model.embedding_model),
        model=model,
        thresholds=Thresholds(
            damaged=settings.threshold_damaged,
            not_damaged=settings.threshold_not_damaged,
        ),
        limits=QualityLimits(),
    )
