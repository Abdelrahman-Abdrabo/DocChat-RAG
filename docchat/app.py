"""Gradio web app. Run with: python -m docchat.app"""
import hashlib
import logging

import gradio as gr

from .config import settings
from .embeddings import build_embedder
from .llm import build_chat_models
from .loaders import ALLOWED_TYPES, load_documents, split_documents
from .pipeline import answer_question
from .retriever import build_hybrid_retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("docchat")

_embedder = None
_answer_llm = None
_verify_llm = None
# Index cache here, NOT in gr.State (a dict in gr.State broke the Gradio API schema).
_cache: dict = {}


def _get_models():
    global _embedder, _answer_llm, _verify_llm
    if _embedder is None:
        _embedder = build_embedder(settings.embedding_model)
    if _answer_llm is None:
        _answer_llm, _verify_llm = build_chat_models()
    return _embedder, _answer_llm, _verify_llm


def _paths(files) -> list[str]:
    return [f if isinstance(f, str) else f.name for f in files]


def _fingerprint(paths: list[str]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def build_retriever(paths: list[str], embedder):
    chunks = split_documents(load_documents(paths), settings.chunk_size, settings.chunk_overlap)
    logger.info("Indexed %d chunks from %d file(s)", len(chunks), len(paths))
    return build_hybrid_retriever(chunks, embedder, settings.top_k, settings.vector_weight)


def respond(question, files, history):
    history = history or []
    try:
        if not question.strip():
            raise ValueError("Question is empty.")
        if not files:
            raise ValueError("Upload at least one document first.")
        paths = _paths(files)
        embedder, answer_llm, verify_llm = _get_models()
        fp = _fingerprint(paths)
        if _cache.get("fp") != fp:  # only re-index when the files changed
            _cache["retriever"] = build_retriever(paths, embedder)
            _cache["fp"] = fp
        result = answer_question(
            question,
            _cache["retriever"],
            answer_llm,
            verify_llm,
            settings.top_k,
            settings.max_retries,
        )
        history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": result.answer},
        ]
        return history, result.verification, ""
    except Exception as e:  # show the error in the chat instead of crashing
        logger.exception("Request failed")
        history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": f"Error: {e}"},
        ]
        return history, "", ""


def _chatbot():
    try:
        return gr.Chatbot(type="messages", height=420)  # Gradio 5
    except TypeError:
        return gr.Chatbot(height=420)  # Gradio 6


def main():
    with gr.Blocks(title="DocChat") as demo:
        gr.Markdown("# DocChat\nAsk questions about your own documents.")
        files = gr.Files(label="Upload documents", file_types=list(ALLOWED_TYPES))
        with gr.Tabs():
            with gr.Tab("Answer"):
                chat = _chatbot()
            with gr.Tab("Verification"):
                verification = gr.Markdown("Verification details appear here after a question.")
        question = gr.Textbox(placeholder="Ask about your documents...", show_label=False)
        question.submit(respond, [question, files, chat], [chat, verification, question], api_name=False)
    demo.launch()  # local only. Pass share=True if you really want a public link.


if __name__ == "__main__":
    main()

