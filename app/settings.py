from pydantic_settings import BaseSettings
from pydantic_settings import SettingsConfigDict
from functools import lru_cache

class Settings(BaseSettings):
    workdir: str = "./_repos"
    codebert_model_path: str = "./models"
    quality_model_path: str = "./models/quality_rf.pkl"
    database_url: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

@lru_cache()
def get_settings():
    return Settings()

settings = get_settings()
