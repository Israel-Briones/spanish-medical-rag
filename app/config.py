"""Configuración por variables de entorno. Nada hardcodeado."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Postgres (el mismo que ya usa MiMédico, o Supabase)
    database_url: str = "postgresql://postgres@localhost:5432/postgres"

    # Embeddings.
    #   EMBEDDER=fastembed  -> modelo real, descarga de HuggingFace la 1a vez
    #   EMBEDDER=hashing    -> determinista, sin descarga. Para tests y CI.
    embedder: str = "fastembed"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dim: int = 384

    # Claude
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-4-5"
    max_agent_steps: int = 6

    # Retrieval
    top_k: int = 5
    # Distancia coseno máxima aceptada. 0 = idéntico, 2 = opuesto.
    # Arriba de este umbral el chunk se descarta en vez de meter ruido al prompt.
    max_distance: float = 0.75

    chunk_chars: int = 900
    chunk_overlap: int = 150


settings = Settings()
