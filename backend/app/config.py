"""Application configuration powered by pydantic-settings."""

from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "sqlite:///./drscreen.db"
    cors_origins: str = "http://localhost:5173,http://localhost:4173,http://localhost:4174,http://127.0.0.1:5173,http://127.0.0.1:4173,http://127.0.0.1:4174"

    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_base_url: str = "https://api.groq.com/openai/v1"

    vapid_public_key: str = ""
    vapid_private_key: str = ""
    vapid_subject: str = "mailto:drscreen-team@example.com"

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def groq_configured(self) -> bool:
        key = self.groq_api_key.strip()
        return bool(key) and not key.startswith("<")

    @property
    def push_enabled(self) -> bool:
        pub = self.vapid_public_key.strip()
        priv = self.vapid_private_key.strip()
        return bool(pub and priv) and not pub.startswith("<") and not priv.startswith("<")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
