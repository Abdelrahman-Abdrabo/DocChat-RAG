"""The two chat models, built with LangChain's ChatOpenAI.

Works with any OpenAI-compatible server: Groq, Gemini, OpenRouter, or Ollama
running on your own machine. To switch provider, edit the .env file. No code changes.

We build two models from the same settings because the two jobs are different:
- the answer model writes a full answer (a little temperature, room for 2000 tokens)
- the checker model must be strict and short (temperature 0, only 300 tokens)
"""
from langchain_openai import ChatOpenAI

from .config import Settings, settings


def build_chat_models(cfg: Settings = settings) -> tuple[ChatOpenAI, ChatOpenAI]:
    """Return (answer model, checker model)."""
    if cfg.llm_provider == "ollama":
        base_url = cfg.llm_base_url or "http://localhost:11434/v1"
        api_key = "ollama"  # Ollama ignores the key but the client needs something
    else:
        base_url, api_key = cfg.llm_base_url, cfg.llm_api_key
        if not api_key:
            raise RuntimeError("LLM_API_KEY is missing. Copy .env.example to .env and add a free key.")

    def chat_model(temperature: float, max_tokens: int) -> ChatOpenAI:
        return ChatOpenAI(
            model=cfg.llm_model,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    return chat_model(temperature=0.2, max_tokens=2000), chat_model(temperature=0, max_tokens=300)

