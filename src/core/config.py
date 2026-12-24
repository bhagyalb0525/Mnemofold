"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for all modules.

    Team members should add new module-specific settings here with defaults
    rather than reading os.environ ad hoc across modules.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini LLM Settings
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    llm_temperature: float = 0.2
    max_llm_calls: int = 150
    mock_llm: bool = False
    llm_cache_path: str = "./cache/llm_cache.json"

    # Shared Memory Settings
    chroma_persist_dir: str = "./data/chroma_db"
    chroma_collection_name: str = "mnemofold_shared_memory"
    embedding_model: str = "all-MiniLM-L6-v2"
    hf_token: str = ""

    # Orchestration Settings
    enable_attacker: bool = True
    max_collaboration_rounds: int = 2
    log_level: str = "INFO"

    @property
    def chroma_path(self) -> Path:
        return Path(self.chroma_persist_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
