"""Turn text into vectors with a local sentence-transformers model.

Runs on your machine and is free: no API key. The model is multilingual, so
Arabic and English documents both work.
"""
from langchain_core.embeddings import Embeddings


def build_embedder(model_name: str) -> Embeddings:
    # Imported inside the function so the tests never download the model.
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},  # unit-length vectors: cosine = dot product
    )
