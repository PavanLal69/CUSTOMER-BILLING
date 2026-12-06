"""Core building blocks adapted from NirDiamant/RAG_Techniques.

This module translates the foundational ``simple_rag.ipynb`` and
``helper_functions.py`` patterns from https://github.com/NirDiamant/RAG_Techniques
into clean, dependency-light Python primitives used across ingestion, retrieval,
generation, and inspection:

- ``replace_t_with_space``: cleans tab artifacts extracted from PDFs/docs.
- ``recursive_split_text``: hierarchical separator-based overlapping chunker
  (mirroring ``RecursiveCharacterTextSplitter`` in ``simple_rag.ipynb``).
- ``show_context``: formats retrieved chunks for debugging and UI inspection.
- ``TECHNIQUE_REGISTRY``: documents the implemented RAG techniques and defaults.
- ``SimpleRAGPipeline``: clean end-to-end basic RAG orchestration facade.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.config import Settings
    from src.embeddings import Embedder
    from src.generate import GeneratedAnswer, GroundedGenerator
    from src.retrieve import RetrievedChunk, Retriever
    from src.vector_store import VectorStore

DEFAULT_RECURSIVE_SEPARATORS: tuple[str, ...] = (
    "\n\n",
    "\n",
    ". ",
    "? ",
    "! ",
    "; ",
    ", ",
    " ",
    "",
)

TECHNIQUE_REGISTRY: list[dict[str, Any]] = [
    {
        "id": "simple",
        "name": "Simple RAG (Baseline)",
        "source": "NirDiamant/RAG_Techniques -> all_rag_techniques/simple_rag.ipynb",
        "description": (
            "Foundational RAG pipeline: clean tabs/whitespace, split text into "
            "overlapping chunks, embed with an open-source vector model, retrieve "
            "top-K chunks purely by cosine similarity, and generate a grounded "
            "answer with citations."
        ),
        "components": [
            "replace_t_with_space",
            "recursive_split_text / heading_aware chunking",
            "dense cosine similarity search",
            "show_context + grounded LLM prompt",
        ],
    },
    {
        "id": "hybrid",
        "name": "Hybrid RAG (Vector + Lexical Rerank)",
        "source": "Extended production baseline",
        "description": (
            "Fetches top retrieval candidates by dense cosine similarity and "
            "reranks them by combining vector similarity with exact-term lexical "
            "coverage so identifiers like P1, SAML, and INR 8,000 stay ranked high."
        ),
        "components": [
            "dense candidate retrieval",
            "content-token coverage + saturated TF reranking",
            "grounded LLM prompt with validated [n] citations",
        ],
    },
    {
        "id": "convo_rag",
        "name": "ConvoRAG (Conversational Multi-Turn RAG)",
        "source": "gurucharanmk/StepByStep-RAG -> ConvoRAG",
        "description": (
            "Carries multi-turn chat history into query contextualization and "
            "grounded prompt construction so follow-up questions resolve prior "
            "entities and topics."
        ),
        "components": [
            "contextualize_question(question, history)",
            "multi-turn chat history in build_messages()",
        ],
    },
    {
        "id": "rag_stream",
        "name": "RAGStream (Real-Time SSE Streaming + CosineExplorer)",
        "source": "gurucharanmk/StepByStep-RAG -> RAGStream & CosineExplorer",
        "description": (
            "Streams generated tokens in real time over Server-Sent Events "
            "(POST /query/stream) and exposes direct embedding cosine similarity "
            "inspection (POST /similarity)."
        ),
        "components": [
            "cosine_similarity() / POST /similarity",
            "generate_stream() / POST /query/stream",
        ],
    },
]


_FOLLOWUP_MARKERS = re.compile(
    r"\b(it|its|they|them|their|those|these|that|this|what about|how about|and for|else|more)\b",
    re.IGNORECASE,
)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute exact cosine similarity from scratch (StepByStep-RAG CosineExplorer)."""
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector dimensions must match ({len(vec_a)} != {len(vec_b)})"
        )
    if not vec_a:
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def contextualize_question(
    question: str,
    history: Sequence[dict[str, str]] | None = None,
    *,
    max_turns: int = 4,
) -> str:
    """Enrich a follow-up question with recent user turns for retrieval (ConvoRAG).

    Preserves standalone questions verbatim and appends prior user-question topic
    context when the follow-up is short or references earlier entities.
    """
    clean = question.strip()
    if not history:
        return clean

    prior_user_turns = [
        str(turn.get("content", "")).strip()
        for turn in history
        if str(turn.get("role", "")).lower() == "user" and str(turn.get("content", "")).strip()
    ]
    if not prior_user_turns:
        return clean

    needs_context = len(clean.split()) <= 8 or bool(_FOLLOWUP_MARKERS.search(clean))
    if not needs_context:
        return clean

    recent = " ".join(prior_user_turns[-max_turns:])
    return f"{recent} {clean}".strip()


def replace_t_with_space(text: str) -> str:
    """Replace tab characters with single spaces (from RAG_Techniques helper_functions).

    PDF extractors and copied markdown tables frequently emit ``\\t`` runs that
    fragment token matching and embeddings.
    """
    return re.sub(r"[ \t]*\t[ \t]*", " ", text)


def _advance_overlap_start(text: str, start: int, end: int, overlap: int) -> int:
    if overlap <= 0:
        return end
    next_start = max(end - overlap, start + 1)
    while (
        next_start < end
        and next_start > 0
        and text[next_start - 1].isalnum()
        and text[next_start].isalnum()
    ):
        next_start += 1
    return next_start


def recursive_split_text(
    text: str,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
    separators: tuple[str, ...] = DEFAULT_RECURSIVE_SEPARATORS,
) -> list[str]:
    """Split text recursively along hierarchical separators with overlap.

    Mirrors ``RecursiveCharacterTextSplitter`` used in ``simple_rag.ipynb`` from
    ``NirDiamant/RAG_Techniques`` while keeping zero external framework coupling.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    cleaned = replace_t_with_space(text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)
    floor = max(40, int(chunk_size * 0.45))

    while start < length:
        hard_end = min(start + chunk_size, length)
        end = hard_end

        if hard_end < length:
            window = cleaned[start:hard_end]
            for separator in separators:
                if not separator:
                    end = hard_end
                    break
                index = window.rfind(separator)
                if index >= floor:
                    end = start + index + len(separator)
                    break

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break

        start = _advance_overlap_start(cleaned, start, end, chunk_overlap)

    return chunks


def show_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks in the readable style of ``helper_functions.show_context``."""
    if not chunks:
        return "No context chunks retrieved."

    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        section = chunk.heading or chunk.title or "(untitled)"
        blocks.append(
            f"Context {index} (score={chunk.score:.4f} | vec={chunk.vector_score:.4f} | "
            f"lex={chunk.lexical_score:.4f}):\n"
            f"Source: {chunk.source} | Section: {section} | Chunk #{chunk.chunk_index}\n"
            f"{chunk.text.strip()}"
        )
    return "\n\n".join(blocks)


@dataclass(slots=True)
class SimpleRAGResult:
    """Output returned by ``SimpleRAGPipeline.ask``."""

    question: str
    answer: GeneratedAnswer
    chunks: list[RetrievedChunk]
    formatted_context: str


class SimpleRAGPipeline:
    """Clean basic RAG facade matching NirDiamant's ``simple_rag`` workflow.

    Pipeline:
        1. ``ingest()`` loads docs, cleans text, chunks, embeds, and saves to vector store.
        2. ``retrieve()`` embeds the query and fetches top-K chunks via vector similarity.
        3. ``ask()`` runs retrieval + grounded generation + citation validation.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        retriever: Retriever | None = None,
        generator: GroundedGenerator | None = None,
    ) -> None:
        from src.embeddings import create_embedder
        from src.generate import GroundedGenerator
        from src.retrieve import Retriever
        from src.vector_store import create_vector_store

        self.settings = settings
        self.embedder = embedder or create_embedder(settings)
        self.store = store or create_vector_store(settings, self.embedder)
        self.retriever = retriever or Retriever(settings, self.store, self.embedder)
        self.generator = generator or GroundedGenerator(settings)

    def ingest(self, *, reset: bool = True, chunking_strategy: str | None = None):
        from src.ingest import ingest_directory

        active_settings = (
            self.settings.with_overrides(chunking_strategy=chunking_strategy)
            if chunking_strategy
            else self.settings
        )
        return ingest_directory(
            active_settings,
            reset=reset,
            embedder=self.embedder,
            store=self.store,
        )

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        retrieval_mode: str = "simple",
    ) -> list[RetrievedChunk]:
        return self.retriever.retrieve(
            question,
            top_k=top_k,
            retrieval_mode=retrieval_mode,
        )

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        retrieval_mode: str = "simple",
    ) -> SimpleRAGResult:
        chunks = self.retrieve(question, top_k=top_k, retrieval_mode=retrieval_mode)
        answer = self.generator.generate(question, chunks)
        return SimpleRAGResult(
            question=question.strip(),
            answer=answer,
            chunks=chunks,
            formatted_context=show_context(chunks),
        )
