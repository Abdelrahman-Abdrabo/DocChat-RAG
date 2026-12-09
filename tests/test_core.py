"""Offline tests: fake embeddings and fake chat models, so no downloads and no API key."""
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from docchat.loaders import split_documents
from docchat.pipeline import NO_ANSWER, answer_question, build_graph
from docchat.retriever import build_hybrid_retriever


class FakeEmbeddings(Embeddings):
    """Bag-of-words vectors: texts that share words get similar vectors.

    Offline, deterministic, and good enough to test the plumbing without
    downloading a real model.
    """

    size = 64

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)

    def _vector(self, text):
        vector = [0.0] * self.size
        for word in text.lower().split():
            word = "".join(character for character in word if character.isalnum())
            if word:
                vector[sum(ord(character) for character in word) % self.size] += 1.0
        length = float(np.linalg.norm(vector)) or 1.0
        return [count / length for count in vector]


class CountingChatModel(FakeListChatModel):
    """A fake chat model that also counts how many times it was called."""

    calls: int = 0

    def _call(self, *args, **kwargs):
        self.calls += 1
        return super()._call(*args, **kwargs)


def chunks(*texts):
    return [Document(page_content=text, metadata={"source": "test.txt"}) for text in texts]


def test_split_documents_cuts_into_chunks():
    text = " ".join(f"Sentence number {number} is here." for number in range(60))
    result = split_documents(chunks(text), chunk_size=200, chunk_overlap=40)
    assert len(result) > 3
    assert all(len(chunk.page_content) <= 200 for chunk in result)


def test_split_documents_drops_duplicate_chunks():
    result = split_documents(chunks("same text", "same text"), chunk_size=200, chunk_overlap=40)
    assert len(result) == 1


def test_keyword_side_prefers_the_matching_chunk():
    retriever = build_hybrid_retriever(
        chunks("cats and dogs", "stock market news", "dogs bark loudly"),
        FakeEmbeddings(),
        top_k=1,
        vector_weight=0.0,  # keywords only
    )
    assert retriever.invoke("stock market")[0].page_content == "stock market news"


def test_hybrid_retriever_finds_the_relevant_chunk():
    retriever = build_hybrid_retriever(
        chunks(
            "The invoice total is 500 dollars.",
            "Weather is sunny in Cairo today.",
            "The team meets on Monday mornings.",
            "Coffee is served in the kitchen.",
            "The printer lives on the second floor.",
        ),
        FakeEmbeddings(),
        top_k=1,
    )
    assert retriever.invoke("invoice total")[0].page_content.startswith("The invoice total")


def test_no_documents_means_no_answer_without_calling_the_model():
    llm = CountingChatModel(responses=["this reply must never be used"])
    result = answer_question("capital of France?", None, llm, llm, debug=False)
    assert result.answer == NO_ANSWER
    assert llm.calls == 0  # the model was never called


def test_graph_is_three_named_nodes():
    graph = build_graph(None, CountingChatModel(responses=[]), CountingChatModel(responses=[]))
    assert {"retrieve", "generate", "verify"} <= set(graph.get_graph().nodes)


def test_pipeline_answers_and_verifies():
    retriever = build_hybrid_retriever(chunks("The invoice total is 500 dollars."), FakeEmbeddings())
    llm = CountingChatModel(
        responses=["It is 500 dollars.", '{"supported": true, "unsupported_claims": [], "notes": ""}']
    )
    result = answer_question("invoice total?", retriever, llm, llm, debug=False)
    assert result.answer == "It is 500 dollars."
    assert "Yes" in result.verification
    assert result.sources
    assert llm.calls == 2  # one answer call, one check call


def test_rejected_answers_are_retried_then_capped():
    retriever = build_hybrid_retriever(chunks("Some passage about invoices and totals."), FakeEmbeddings())
    rejected = '{"supported": false, "unsupported_claims": ["made up"]}'
    llm = CountingChatModel(responses=["draft", rejected] * 3)
    result = answer_question("invoices?", retriever, llm, llm, max_retries=2, debug=False)
    assert llm.calls == 6  # 3 attempts, each one answer + one check
    assert "No" in result.verification


def test_unreadable_checker_reply_keeps_the_answer():
    retriever = build_hybrid_retriever(chunks("The invoice total is 500 dollars."), FakeEmbeddings())
    llm = CountingChatModel(responses=["It is 500 dollars.", "sorry, no json here"])
    result = answer_question("invoice total?", retriever, llm, llm, debug=False)
    assert result.answer == "It is 500 dollars."
    assert "unreadable" in result.verification

