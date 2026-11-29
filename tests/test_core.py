import numpy as np

from docchat.loaders import split_text
from docchat.pipeline import NO_ANSWER, answer_question
from docchat.retriever import BM25, HybridRetriever


class FakeEmbedder:
    """Bag-of-letters vectors: deterministic and offline, good enough to test the plumbing."""

    def embed(self, texts):
        out = np.zeros((len(texts), 26))
        for i, t in enumerate(texts):
            for ch in t.lower():
                if "a" <= ch <= "z":
                    out[i, ord(ch) - 97] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def ask(self, prompt, **kw):
        self.calls += 1
        return self.replies.pop(0)


def test_split_text_overlaps_and_drops_noise():
    text = ("Sentence number one is here. " * 60).strip()
    chunks = split_text(text, size=200, overlap=40)
    assert len(chunks) > 3
    assert all(len(c) <= 200 for c in chunks)
    assert split_text("tiny") == []


def test_bm25_prefers_matching_doc():
    s = BM25(["cats and dogs", "stock market news", "dogs bark loudly"]).scores("stock market")
    assert s.argmax() == 1


def test_hybrid_finds_relevant_chunk():
    chunks = ["The invoice total is 500 dollars.", "Weather is sunny in Cairo today."]
    r = HybridRetriever(chunks, FakeEmbedder())
    assert r.search("invoice total", k=1) == [chunks[0]]


def test_pipeline_happy_path():
    r = HybridRetriever(["The invoice total is 500 dollars."], FakeEmbedder())
    llm = FakeLLM(["It is 500 dollars.", '{"supported": true, "unsupported_claims": []}'])
    res = answer_question("invoice total?", r, llm)
    assert res.answer == "It is 500 dollars."
    assert "Yes" in res.verification


def test_pipeline_no_passages():
    # With no chunks indexed, the pipeline says NO_ANSWER without calling the LLM.
    r = HybridRetriever([], FakeEmbedder())
    llm = FakeLLM([])
    res = answer_question("capital of France?", r, llm)
    assert res.answer == NO_ANSWER
    assert llm.calls == 0


def test_pipeline_retries_are_capped():
    r = HybridRetriever(["Some passage about invoices and totals."], FakeEmbedder())
    bad = '{"supported": false, "unsupported_claims": ["made up"]}'
    llm = FakeLLM(["draft", bad] * 3)
    res = answer_question("invoices?", r, llm, max_retries=2)
    assert llm.calls == 3 * 2  # 3 attempts x (answer + verify), then stops
    assert "No" in res.verification
