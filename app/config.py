from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr
    gemini_model: str = "gemini-3-flash-preview"

    gemini_timeout_ms: int = Field(default=30_000, gt=0)
    gemini_max_attempts: int = Field(default=3, ge=1, le=5)
    gemini_initial_backoff_seconds: float = Field(default=0.5, gt=0)
    gemini_max_backoff_seconds: float = Field(default=4.0, gt=0)
