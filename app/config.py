from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM Providers
    llm_provider: str = "ollama"            # ollama | gemini | openai | anthropic
    fallback_provider: str = "ollama"

    ollama_base_url: str = "http://localhost:11434"
    ollama_supervisor_model: str = "llama3.1:8b"
    ollama_specialist_model: str = "llama3.1:8b"

    google_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-20250514"

    # Memory & Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_persist_dir: str = "./data/chroma_db"

    # Infrastructure
    database_url: str = "postgresql+psycopg://triad_user:triad_password@localhost:5432/triad_db"
    postgres_checkpoint_uri: str = "postgresql://triad_user:triad_password@localhost:5432/triad_db?sslmode=disable"
    redis_url: str = "redis://localhost:6379/0"

    # Guardrails
    confidence_threshold: float = 0.70
    auto_refund_limit_usd: float = 100.00
    max_handoffs: int = 4


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached singleton so .env is parsed only once per process."""
    return Settings()