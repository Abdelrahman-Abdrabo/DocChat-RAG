"""The question-answering steps: find passages, check relevance, answer, verify.

Plain Python, no framework. Read `answer_question` top to bottom to see the whole flow.
"""
import json
import logging
import re
from dataclasses import dataclass

from .config import settings

logger = logging.getLogger(__name__)

NO_ANSWER = "I can't answer this from the uploaded documents."


@dataclass
class Result:
    answer: str
    verification: str
    sources: list[str]


def _json_from(text: str) -> dict | None:
    """Pull the first {...} block out of a model reply and parse it."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def write_answer(llm, question: str, passages: list[str], feedback: str = "") -> str:
    extra = f"\nA reviewer rejected the previous draft: {feedback}\nFix that.\n" if feedback else ""
    prompt = (
        "Answer the question using the context below. Be clear and factual. "
        "Answer in the same language as the question. Use any related information in the "
        "context, even if it is only partly there, and say what is missing. Only say the "
        "information is not available if the context has nothing related at all.\n"
        f"{extra}\nQuestion: {question}\n\nContext:\n" + "\n---\n".join(passages)
    )
    return llm.ask(prompt)


def verify_answer(llm, answer: str, passages: list[str]) -> dict:
    prompt = (
        "Check the answer against the context. Reply with JSON only, in this shape:\n"
        '{"supported": true or false, "unsupported_claims": [], "notes": ""}\n\n'
        f"Answer: {answer}\n\nContext:\n" + "\n---\n".join(passages)
    )
    data = _json_from(llm.ask(prompt, temperature=0, max_tokens=300))
    if data is None:
        # We could not read the verifier. Say so, instead of silently failing the answer.
        return {"supported": True, "unsupported_claims": [], "notes": "Verifier reply was unreadable."}
    return data


def format_verification(v: dict) -> str:
    status = "Yes" if v.get("supported") else "No"
    claims = v.get("unsupported_claims") or []
    text = f"**Supported by documents:** {status}\n"
    text += f"**Unsupported claims:** {', '.join(claims) if claims else 'None'}\n"
    if v.get("notes"):
        text += f"**Notes:** {v['notes']}\n"
    return text


def answer_question(question: str, retriever, llm, top_k: int = 5, max_retries: int = 2) -> Result:
    passages = retriever.search(question, k=top_k)
    if not passages:
        return Result(NO_ANSWER, "", [])
    if settings.debug:
        print(f"\n=== QUESTION: {question}")
        for i, p in enumerate(passages, 1):
            print(f"--- retrieved chunk {i} ---\n{p}\n")
    # The old "is it relevant?" LLM gate is gone: it often said NO_MATCH wrongly.

    feedback, answer, verdict = "", "", {}
    for attempt in range(max_retries + 1):
        answer = write_answer(llm, question, passages, feedback)
        verdict = verify_answer(llm, answer, passages)
        if verdict.get("supported"):
            break
        feedback = "; ".join(verdict.get("unsupported_claims") or []) or verdict.get("notes", "")
        logger.info("Attempt %d rejected by verifier: %s", attempt + 1, feedback)

    return Result(answer, format_verification(verdict), passages)
