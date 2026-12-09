"""The question-answering pipeline, written as a small LangGraph graph.

The whole flow, read from top to bottom of `build_graph`:

    START -> retrieve -> generate -> verify -> END
                            ^           |
                            +-- retry --+     (only when the checker rejects the answer)

Every node is a plain function that receives the state and returns only the keys
it changed. The two conditional edges are the only places that decide where to go
next: stop when nothing was found, and retry when the checker says the answer is
not supported by the documents.
"""
import logging
from dataclasses import dataclass
from typing import TypedDict

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from .config import settings

logger = logging.getLogger(__name__)

NO_ANSWER = "I can't answer this from the uploaded documents."

# The answer prompt. {feedback} is empty on the first try and carries the
# checker's complaints on a retry.
ANSWER_RULES = (
    "Answer the question using the context below. Be clear and factual. "
    "Answer in the same language as the question. Use any related information in the "
    "context, even if it is only partly there, and say what is missing. Only say the "
    "information is not available if the context has nothing related at all."
)
ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", ANSWER_RULES),
        ("human", "{feedback}Question: {question}\n\nContext:\n{context}"),
    ]
)

# The checker prompt. Doubled braces are how a prompt template prints one real brace.
VERIFY_RULES = (
    "Check the answer against the context. Reply with JSON only, in this shape:\n"
    '{{"supported": true or false, "unsupported_claims": [], "notes": ""}}'
)
VERIFY_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", VERIFY_RULES),
        ("human", "Answer: {answer}\n\nContext:\n{context}"),
    ]
)


class ChatState(TypedDict):
    """What travels through the graph. Each node reads and writes parts of it."""

    question: str        # the user's question, never changes
    passages: list[str]  # chunks found by retrieve
    answer: str          # the current draft answer
    feedback: str        # why the checker rejected the last draft
    verdict: dict        # the checker's JSON
    attempts: int        # how many drafts we have written


@dataclass
class Result:
    answer: str
    verification: str
    sources: list[str]


def format_verification(verdict: dict) -> str:
    status = "Yes" if verdict.get("supported") else "No"
    claims = verdict.get("unsupported_claims") or []
    text = f"**Supported by documents:** {status}\n"
    text += f"**Unsupported claims:** {', '.join(claims) if claims else 'None'}\n"
    if verdict.get("notes"):
        text += f"**Notes:** {verdict['notes']}\n"
    return text


def build_graph(retriever, answer_llm, verify_llm, top_k: int = 5, max_retries: int = 2, debug: bool = False):
    """Build and compile the retrieve -> generate -> verify graph."""
    answer_chain = ANSWER_PROMPT | answer_llm | StrOutputParser()
    verify_chain = VERIFY_PROMPT | verify_llm | JsonOutputParser()

    def retrieve(state: ChatState) -> dict:
        """Node 1: ask the hybrid retriever for the best chunks."""
        if retriever is None:
            return {"passages": []}
        documents = retriever.invoke(state["question"])[:top_k]
        passages = [document.page_content for document in documents]
        if debug:
            print(f"\n=== QUESTION: {state['question']}")
            for number, passage in enumerate(passages, 1):
                print(f"--- retrieved chunk {number} ---\n{passage}\n")
        return {"passages": passages}

    def generate(state: ChatState) -> dict:
        """Node 2: write (or rewrite) the answer from the chunks."""
        feedback = ""
        if state["feedback"]:
            feedback = f"A reviewer rejected the previous draft: {state['feedback']}\nFix that.\n\n"
        answer = answer_chain.invoke(
            {
                "question": state["question"],
                "context": "\n---\n".join(state["passages"]),
                "feedback": feedback,
            }
        )
        return {"answer": answer.strip(), "attempts": state["attempts"] + 1}

    def verify(state: ChatState) -> dict:
        """Node 3: ask the checker whether the answer is supported by the chunks."""
        try:
            verdict = verify_chain.invoke(
                {"answer": state["answer"], "context": "\n---\n".join(state["passages"])}
            )
            if not isinstance(verdict, dict):
                raise TypeError("the checker must reply with a JSON object")
        except (OutputParserException, ValueError, TypeError):  # unreadable reply: keep the answer
            verdict = {"supported": True, "unsupported_claims": [], "notes": "Verifier reply was unreadable."}
        if not verdict.get("supported"):
            logger.info("Attempt %d rejected by the checker", state["attempts"])
        feedback = "; ".join(verdict.get("unsupported_claims") or []) or verdict.get("notes", "")
        return {"verdict": verdict, "feedback": feedback}

    def after_retrieve(state: ChatState) -> str:
        """Conditional edge 1: nothing found means there is nothing to answer."""
        return "generate" if state["passages"] else END

    def after_verify(state: ChatState) -> str:
        """Conditional edge 2: stop when the answer is supported, retry when it is not."""
        if state["verdict"].get("supported"):
            return END
        return "generate" if state["attempts"] <= max_retries else END

    graph = StateGraph(ChatState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("verify", verify)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", after_retrieve, {"generate": "generate", END: END})
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges("verify", after_verify, {"generate": "generate", END: END})
    return graph.compile()


def answer_question(
    question: str,
    retriever,
    answer_llm,
    verify_llm,
    top_k: int = 5,
    max_retries: int = 2,
    debug: bool | None = None,
) -> Result:
    """Run the graph once and return the answer, the verification text and the chunks used."""
    graph = build_graph(
        retriever,
        answer_llm,
        verify_llm,
        top_k=top_k,
        max_retries=max_retries,
        debug=settings.debug if debug is None else debug,
    )
    final_state = graph.invoke(
        {
            "question": question,
            "passages": [],
            "answer": "",
            "feedback": "",
            "verdict": {},
            "attempts": 0,
        }
    )
    if not final_state["passages"]:
        return Result(NO_ANSWER, "", [])
    return Result(
        answer=final_state["answer"],
        verification=format_verification(final_state["verdict"]),
        sources=final_state["passages"],
    )

