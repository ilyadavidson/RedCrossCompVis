from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from damage_classifier.domain.models import Thresholds


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    kobo_url: str = "https://kobo.ifrc.org"
    kobo_token: SecretStr = SecretStr("")
    kobo_asset_uid: str = ""

    # Kobo's REST Service must send this in the X-API-Key header; other callers are refused.
    webhook_api_key: SecretStr = SecretStr("")

    threshold_damaged: float = 0.8
    threshold_not_damaged: float = 0.2

    # Trained classifiers; the service and the nightly retraining use the newest one.
    models_dir: Path = Path("models")

    def thresholds(self) -> Thresholds:
        return Thresholds(damaged=self.threshold_damaged, not_damaged=self.threshold_not_damaged)


def get_settings() -> Settings:
    return Settings()
