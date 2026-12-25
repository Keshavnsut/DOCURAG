from functools import lru_cache

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    database_url: SecretStr = SecretStr("")
    database_url_unpooled: SecretStr | None = None
    gemini_api_key: SecretStr = SecretStr("")
    gemini_chat_model: str = "gemini-3.8-flash"
    gemini_embedding_model: str = "gemini-embedding-2"
    # The initial pgvector migration creates vector(768); change it with a new migration.
    gemini_embedding_dimensions: int = Field(default=768, ge=768, le=768)
    app_access_token: SecretStr | None = None

    max_upload_mb: int = Field(default=20, ge=1, le=200)
    chunk_size: int = Field(default=1100, ge=300, le=5000)
    chunk_overlap: int = Field(default=160, ge=0, le=1000)
    retrieval_limit: int = Field(default=5, ge=1, le=20)
    max_context_chars: int = Field(default=14000, ge=1000, le=50000)
    embedding_batch_size: int = Field(default=32, ge=1, le=100)

    @model_validator(mode="after")
    def validate_chunk_settings(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        return self

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
