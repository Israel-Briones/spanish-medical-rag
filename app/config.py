"""Configuration via environment variables. Nothing hardcoded."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Postgres with the pgvector extension.
    database_url: str = "postgresql://postgres@localhost:5432/postgres"

    # Embeddings.
    #   EMBEDDER=fastembed  -> real model, downloaded from HuggingFace on first run
    #   EMBEDDER=hashing    -> deterministic, no download. For tests and CI.
    embedder: str = "fastembed"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dim: int = 384

    # Claude
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-4-5"
    max_agent_steps: int = 6

    # Retrieval
    top_k: int = 5
    # Maximum accepted cosine distance. 0 = identical, 2 = opposite.
    # Above this threshold a chunk is dropped rather than adding noise to the prompt.
    max_distance: float = 0.75

    chunk_chars: int = 900
    chunk_overlap: int = 150


settings = Settings()
