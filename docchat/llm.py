"""One place that talks to the language model.

Works with any OpenAI-compatible server: Groq, Gemini, OpenRouter, or Ollama locally.
To switch provider, change the .env file. No code changes.
"""
from openai import OpenAI

from .config import settings


class LLM:
    def __init__(self):
        if settings.llm_provider == "ollama":
            base_url = settings.llm_base_url or "http://localhost:11434/v1"
            api_key = "ollama"  # Ollama ignores the key but the client needs something
        else:
            base_url, api_key = settings.llm_base_url, settings.llm_api_key
            if not api_key:
                raise RuntimeError("LLM_API_KEY is missing. Copy .env.example to .env and add a free key.")
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = settings.llm_model

    def ask(self, prompt: str, temperature: float = 0.2, max_tokens: int = 2000) -> str:
        reply = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (reply.choices[0].message.content or "").strip()
