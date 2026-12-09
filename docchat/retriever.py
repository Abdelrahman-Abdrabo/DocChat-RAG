"""Hybrid search: keyword search (BM25) plus meaning search (embeddings), fused by LangChain.

Both retrievers search the same chunks. `EnsembleRetriever` runs them and merges
their two rankings with reciprocal rank fusion, so a chunk that both retrievers
found beats a chunk that only one of them found.
"""
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore


def build_hybrid_retriever(
    documents: list[Document],
    embedder: Embeddings,
    top_k: int = 5,
    vector_weight: float = 0.5,
) -> EnsembleRetriever | None:
    """Build the retriever over the chunks. Returns None when there is nothing to search."""
    if not documents:
        return None

    # Each side fetches more candidates than we finally keep: fusion can only
    # pick from the two lists it is given.
    candidates = top_k * 4

    # 1. Keyword side: BM25 over the chunks.
    keyword_retriever = BM25Retriever.from_documents(documents)
    keyword_retriever.k = candidates

    # 2. Meaning side: the same chunks as vectors, searched by similarity.
    store = InMemoryVectorStore(embedding=embedder)
    store.add_documents(documents)
    meaning_retriever = store.as_retriever(search_kwargs={"k": candidates})

    # 3. Fuse both rankings. The weights add up to 1: vector_weight for meaning,
    #    the rest for keywords.
    return EnsembleRetriever(
        retrievers=[keyword_retriever, meaning_retriever],
        weights=[1 - vector_weight, vector_weight],
    )

