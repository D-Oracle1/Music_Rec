"""
Application configuration using pydantic-settings.
All settings can be overridden via environment variables or .env file.
"""
import logging
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --- Database ---
    DATABASE_URL: str = "postgresql://postgres:password@localhost:5432/music_rec"

    # --- Recommendation Engine ---
    # Alpha controls the content-based weight; (1 - alpha) is collaborative weight.
    HYBRID_ALPHA: float = 0.5
    TOP_N_RECOMMENDATIONS: int = 10
    # Minimum interactions before collaborative filtering kicks in
    MIN_INTERACTIONS_FOR_CF: int = 3

    # --- Cache ---
    CACHE_TTL_SECONDS: int = 300  # 5 minutes

    # --- Logging ---
    LOG_LEVEL: str = "INFO"

    # --- Data paths ---
    SAMPLE_SONGS_PATH: str = "data/sample_songs.csv"
    USER_HISTORY_PATH: str = "data/user_history.csv"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache()
def get_settings() -> Settings:
    return Settings()


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
