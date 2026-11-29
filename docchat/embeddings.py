"""Turn text into vectors. Runs locally and is free: no API key."""
import numpy as np


class LocalEmbedder:
    def __init__(self, model_name: str):
        # Imported here so the tests and the CLI help don't need to load the big model.
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))
