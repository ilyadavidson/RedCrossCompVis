from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    kobo_url: str = "https://kobo.ifrc.org"
    kobo_token: SecretStr = SecretStr("")
    kobo_asset_uid: str = ""

    embedding_model: str = "facebook/dinov2-base"
    threshold_damaged: float = 0.8
    threshold_not_damaged: float = 0.2

    data_dir: Path = Path("data")
    models_dir: Path = Path("models")


def get_settings() -> Settings:
    return Settings()
