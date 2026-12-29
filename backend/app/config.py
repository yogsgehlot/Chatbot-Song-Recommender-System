"""
Application settings loaded from environment variables.
Uses pydantic-settings for type-safe configuration management.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All application configuration — sourced from .env or environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- Application ----
    app_env: Literal["development", "production", "test"] = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000

    # ---- Database ----
    database_url: str = "sqlite+aiosqlite:///./data/music_recommender.db"

    # ---- LLM Provider ----
    llm_provider: Literal["gemini", "openai", "anthropic", "ollama"] = "gemini"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    anthropic_api_key: str = ""
    anthropic_model: str = "claude-haiku-5-5"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # ---- Recommendation Engine ----
    default_recommendation_count: int = Field(default=5, ge=1, le=20)
    content_weight: float = 0.6
    mood_weight: float = 0.3
    popularity_weight: float = 0.1

    # ---- Dataset ----
    dataset_path: str = "./data/songs.csv"

    # ---- Abuse protection ----
    # Chat messages per minute and client; each one costs up to 4 AI calls. 0 = no limit.
    chat_rate_limit_per_minute: int = Field(default=10, ge=0)

    # ---- CORS ----
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"

    # ---- Logging ----
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator("content_weight", "mood_weight", "popularity_weight")
    @classmethod
    def validate_weight(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("Weights must be between 0.0 and 1.0")
        return v

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",")]

    @property
    def is_development(self) -> bool:
        return self.app_env == "development"


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance — read once at startup."""
    return Settings()
