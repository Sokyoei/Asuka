"""
config form environment variables and .env file
"""

import sys
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from asuka import ASUKA_ROOT


class Settings(BaseSettings):
    DEBUG: bool = False

    # dir
    LOG_DIR: Path = ASUKA_ROOT / "logs"
    DOWNLOAD_DIR: Path = ASUKA_ROOT / "downloads"
    MODELS_DIR: Path = ASUKA_ROOT / "models"
    DATA_DIR: Path = ASUKA_ROOT / "data"
    VIDEOS_DIR: Path = ASUKA_ROOT / "videos"
    IMAGES_DIR: Path = ASUKA_ROOT / "images"

    # make dir
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # API Keys
    OPENROUTER_API_KEY: str = ""
    DEEPSEEK_API_KEY: str = ""
    SILICONFLOW_API_KEY: str = ""
    MODELSCOPE_API_KEY: str = ""
    ZHIPU_API_KEY: str = ""
    ULTRALYTICS_API_KEY: str = ""

    model_config = SettingsConfigDict(
        env_file=[ASUKA_ROOT / ".env", ASUKA_ROOT / ".env.dev", ASUKA_ROOT / ".env.prod"],
        env_file_encoding="utf-8",
        extra="ignore",
    )


if sys.version_info >= (3, 8):  # noqa: UP036

    @lru_cache
    def get_settings() -> Settings:
        return Settings()

else:

    @lru_cache(128)
    def get_settings() -> Settings:
        return Settings()


settings = get_settings()

__all__ = ["settings"]
