from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    PROJECT_NAME: str = "RAG Document Q&A Service"

    # Swappable provider backends. "local" needs no network/API key and is
    # used by default (and in CI/tests); "openai" and "huggingface" are
    # production options — see README for how to enable them.
    EMBEDDING_PROVIDER: Literal["local", "huggingface", "openai"] = "local"
    LLM_PROVIDER: Literal["extractive", "openai"] = "extractive"

    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o-mini"
    HUGGINGFACE_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    EMBEDDING_DIM: int = 384

    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    TOP_K: int = 4

    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_ENABLED: bool = True
    CACHE_TTL_SECONDS: int = 3600

    class Config:
        env_file = ".env"


settings = Settings()
