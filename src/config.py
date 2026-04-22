from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    APP_ENV: str = "development"
    APP_DEBUG: bool = False

    OPENROUTER_API_KEY: str = ""
    LLM_BASE_URL: str = "https://openrouter.ai/api/v1"
    LLM_MODEL: str = "x-ai/grok-4.1-fast"

    PHOENIX_COLLECTOR_ENDPOINT: str = ""
    PHOENIX_PROJECT_NAME: str = "brightsource"


@lru_cache
def get_settings() -> Settings:
    return Settings()
