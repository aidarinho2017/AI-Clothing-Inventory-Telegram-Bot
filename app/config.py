from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    TELEGRAM_BOT_TOKEN: str
    OPENAI_API_KEY: str
    OPENAI_VISION_MODEL: str = "gpt-4o-mini"
    DATABASE_URL: str = "postgresql+asyncpg://clothing:clothing@localhost:5432/clothing"
    CLIP_MODEL_NAME: str = "openai/clip-vit-base-patch32"
    MIN_CONFIDENCE_THRESHOLD: float = 0.70
    LOG_LEVEL: str = "INFO"

    # Comma-separated allowlist; empty list means anyone can use the bot.
    TELEGRAM_ALLOWED_USER_IDS: str = Field(default="")

    @property
    def allowed_user_ids(self) -> list[int]:
        if not self.TELEGRAM_ALLOWED_USER_IDS.strip():
            return []
        return [int(x) for x in self.TELEGRAM_ALLOWED_USER_IDS.split(",") if x.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
