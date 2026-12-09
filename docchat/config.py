"""All settings in one place. Values come from environment variables or a .env file."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "openai_compatible")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    llm_model: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    chunk_size: int = 1000        # characters per chunk
    chunk_overlap: int = 100     # characters shared between neighbouring chunks
    top_k: int = 5               # chunks sent to the LLM
    debug: bool = os.getenv("DOCCHAT_DEBUG", "1") == "1"  # print retrieved chunks in the terminal
    vector_weight: float = 0.5   # meaning vs keyword weight in the hybrid retriever
    max_retries: int = 2         # how many times we redo an answer the checker rejects
    max_total_mb: int = 100      # upload size limit


settings = Settings()
