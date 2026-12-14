from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = "sqlite:///./researchsphere.db"
    chroma_db_path: Path = Path("storage/chroma")
    upload_dir: Path = Path("storage/uploads")
    groq_api_key: SecretStr = SecretStr("")
    tavily_api_key: SecretStr = SecretStr("")
    groq_model: str = "openai/gpt-oss-20b"
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = Field(500, ge=32, le=8000)
    chunk_overlap: int = Field(100, ge=0)
    retrieval_top_k: int = Field(4, ge=1, le=20)
    retrieval_max_distance: float = Field(0.75, ge=0, le=2)
    retrieval_context_chars: int = Field(6000, ge=256, le=40000)
    retrieval_mmr_lambda: float = Field(0.75, ge=0, le=1)
    history_chars: int = Field(8000, ge=256, le=40000)
    max_upload_mb: int = Field(25, ge=1, le=200)
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    @model_validator(mode="after")
    def validate_overlap(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self


@lru_cache
def settings() -> Settings:
    return Settings()
