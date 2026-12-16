"""Central configuration, read from environment variables or a .env file."""

from functools import lru_cache

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Models
    openai_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # Web search fallback (optional). Without a key, the agent answers from your documents only.
    tavily_api_key: str | None = None
    web_results: int = 3

    # Vector store
    chroma_dir: str = ".chroma"
    collection: str = "documents"

    # Chunking and retrieval (tune these with eval/run_ragas.py)
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4

    # Self-correction limits: keep the graph from looping forever
    max_rewrites: int = 2
    max_generations: int = 2

    # Answer cache (Redis if REDIS_URL is set and reachable, otherwise in-memory)
    redis_url: str | None = None
    cache_ttl_seconds: int = 3600


@lru_cache
def get_settings() -> Settings:
    # Also export .env to the process environment: LangChain reads OPENAI_API_KEY and the
    # LANGSMITH_* tracing variables directly from os.environ. Real environment variables win.
    load_dotenv(override=False)
    return Settings()
