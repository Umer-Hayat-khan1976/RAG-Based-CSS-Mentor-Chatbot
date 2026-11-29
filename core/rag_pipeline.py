"""The question-to-answer pipeline, in the exact order of the specification.

banned-word check (question) -> retrieval -> relevance threshold ->
LLM -> banned-word check (answer) -> source citations
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from core.embedding_manager import EmbeddingError
from core.llm_handler import LLMError, LLMHandler
from core.retriever import RetrievedChunk, Retriever
from core.vector_store import VectorStoreError
from security.banned_word_filter import BannedWordFilter

logger = logging.getLogger("css_mentor_nexus.pipeline")

NO_CONTEXT_MESSAGE = (
    "I couldn't find sufficient information about this question in the uploaded knowledge base. "
    "Please upload relevant CSS/PMS study material or try asking a different question."
)
BANNED_QUESTION_MESSAGE = "Your message contains a restricted term and cannot be processed. Please rephrase your question."
BANNED_ANSWER_MESSAGE = "I cannot provide this response because it contains restricted content. Please try rephrasing your question."
EMPTY_KB_MESSAGE = "The knowledge base is empty. Open **Upload Documents** and index your CSS/PMS study material first."
EMPTY_QUESTION_MESSAGE = "Please type a question."
UNKNOWN_PREFIX = "i don't know based on the currently uploaded documents"


@dataclass
class ChatResponse:
    answer: str
    status: str  # ok | unknown | no_context | empty_kb | banned_question | banned_answer | llm_error | error | empty_question
    chunks: list[RetrievedChunk] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


def format_sources(chunks: list[RetrievedChunk]) -> list[str]:
    """Unique 'filename - location' labels, taken from real retrieved chunks only."""
    seen, labels = set(), []
    for chunk in chunks:
        label = f"{chunk.source} - {chunk.location}" if chunk.location else chunk.source
        if label not in seen:
            seen.add(label)
            labels.append(label)
    return labels


def answer_question(
    question: str,
    retriever: Retriever,
    llm: LLMHandler,
    banned_filter: BannedWordFilter,
    indexed_chunk_count: int,
) -> ChatResponse:
    question = (question or "").strip()
    if not question:
        return ChatResponse(EMPTY_QUESTION_MESSAGE, "empty_question")

    if banned_filter.contains_banned(question):
        return ChatResponse(BANNED_QUESTION_MESSAGE, "banned_question")

    if indexed_chunk_count == 0:
        return ChatResponse(EMPTY_KB_MESSAGE, "empty_kb")

    try:
        result = retriever.retrieve(question)
    except (EmbeddingError, VectorStoreError):
        return ChatResponse("Search is temporarily unavailable. Please try again.", "error")
    except Exception:
        logger.exception("Retrieval failed")
        return ChatResponse("Something went wrong while searching the knowledge base.", "error")

    if not result.relevant:  # the LLM is NOT called
        return ChatResponse(NO_CONTEXT_MESSAGE, "no_context")

    try:
        answer = llm.generate(question, result.chunks)
    except LLMError as exc:
        return ChatResponse(str(exc), "llm_error", chunks=result.chunks)
    except Exception:
        logger.exception("LLM call failed unexpectedly")
        return ChatResponse("The language model call failed unexpectedly.", "llm_error", chunks=result.chunks)

    if banned_filter.contains_banned(answer):
        return ChatResponse(BANNED_ANSWER_MESSAGE, "banned_answer")

    if answer.lower().lstrip("'\" ").startswith(UNKNOWN_PREFIX):
        return ChatResponse(answer, "unknown", chunks=result.chunks)

    return ChatResponse(answer, "ok", chunks=result.chunks, sources=format_sources(result.chunks))
