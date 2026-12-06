from __future__ import annotations

from pathlib import Path

import pytest

from src.config import Settings
from src.embeddings import HashingEmbedder, create_embedder
from src.rag_techniques import (
    SimpleRAGPipeline,
    recursive_split_text,
    replace_t_with_space,
    show_context,
)
from src.retrieve import RetrievedChunk
from src.vector_store import SQLiteVectorStore, VectorRecord


def test_replace_t_with_space_cleans_tabs() -> None:
    raw = "P1\tCritical\t\t15 minutes\nNext\tline"
    assert replace_t_with_space(raw) == "P1 Critical 15 minutes\nNext line"


def test_recursive_split_text_respects_size_and_overlap() -> None:
    paragraph = "Orbit supports SAML 2.0 SSO on Growth and Enterprise plans. " * 12
    chunks = recursive_split_text(paragraph, chunk_size=220, chunk_overlap=50)

    assert len(chunks) > 2
    assert all(len(chunk) <= 220 for chunk in chunks)
    assert any(chunks[i][-30:] in chunks[i + 1] for i in range(len(chunks) - 1))


def test_recursive_split_text_validates_bounds() -> None:
    with pytest.raises(ValueError):
        recursive_split_text("hello", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        recursive_split_text("hello", chunk_size=100, chunk_overlap=100)


def test_show_context_formats_retrieved_chunks() -> None:
    assert show_context([]) == "No context chunks retrieved."
    chunk = RetrievedChunk(
        id="c1",
        text="Eligible employees receive 20 days of PTO.",
        source="handbook.md",
        title="Handbook",
        heading="Handbook > PTO",
        chunk_index=0,
        score=0.81,
        vector_score=0.81,
        lexical_score=0.75,
        metadata={},
    )
    rendered = show_context([chunk])
    assert "Context 1" in rendered
    assert "Source: handbook.md" in rendered
    assert "20 days of PTO" in rendered


def test_simple_rag_pipeline_end_to_end(settings: Settings) -> None:
    pipeline = SimpleRAGPipeline(settings)
    report = pipeline.ingest(reset=True, chunking_strategy="recursive")

    assert report.documents == 2
    assert report.chunks > 0
    assert report.chunking_strategy == "recursive"

    result = pipeline.ask("How many PTO days do employees get?", top_k=3, retrieval_mode="simple")
    assert result.chunks
    assert "20 days" in result.answer.text
    assert result.answer.citations
    assert "Context 1" in result.formatted_context


def test_create_embedder_hash_and_sqlite_chunk_ops(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path,
        vector_dir=tmp_path / "vs",
        embedding_backend="hash",
        vector_backend="sqlite",
    )
    embedder = create_embedder(settings)
    assert isinstance(embedder, HashingEmbedder)

    store = SQLiteVectorStore(tmp_path / "vs" / "test.sqlite3")
    vec = embedder.embed_documents(["hello world", "second doc"])
    store.add(
        [
            VectorRecord(
                id="id-1",
                text="hello world",
                embedding=vec[0],
                metadata={
                    "source": "a.md",
                    "title": "Doc A",
                    "heading": "Intro",
                    "chunk_index": 0,
                    "doc_id": "d1",
                    "content_hash": "h1",
                },
            ),
            VectorRecord(
                id="id-2",
                text="second doc",
                embedding=vec[1],
                metadata={
                    "source": "b.md",
                    "title": "Doc B",
                    "heading": "Body",
                    "chunk_index": 0,
                    "doc_id": "d2",
                    "content_hash": "h2",
                },
            ),
        ]
    )
    assert store.chunk_count() == 2
    assert store.chunk_count(source="a.md") == 1
    chunks = store.list_chunks(source="a.md")
    assert len(chunks) == 1
    assert chunks[0]["id"] == "id-1"
    assert chunks[0]["dimension"] == 768

    removed = store.delete_source("a.md")
    assert removed == 1
    assert store.count() == 1
    store.close()


def test_faiss_vector_store_persists_searches_and_deletes(tmp_path: Path) -> None:
    pytest.importorskip("faiss")
    from src.vector_store import FAISSVectorStore

    embedder = HashingEmbedder()
    store_dir = tmp_path / "faiss_store"
    store = FAISSVectorStore(store_dir)
    vecs = embedder.embed_documents(["PTO policy gives 20 days", "Security MFA policy"])
    store.add(
        [
            VectorRecord(
                id="f1",
                text="PTO policy gives 20 days",
                embedding=vecs[0],
                metadata={
                    "source": "handbook.md",
                    "title": "Handbook",
                    "heading": "PTO",
                    "chunk_index": 0,
                    "doc_id": "d1",
                    "content_hash": "h1",
                },
            ),
            VectorRecord(
                id="f2",
                text="Security MFA policy",
                embedding=vecs[1],
                metadata={
                    "source": "security.md",
                    "title": "Security",
                    "heading": "MFA",
                    "chunk_index": 0,
                    "doc_id": "d2",
                    "content_hash": "h2",
                },
            ),
        ]
    )

    reloaded = FAISSVectorStore(store_dir)
    assert reloaded.count() == 2
    hits = reloaded.search(embedder.embed_query("20 days PTO"), top_k=1)
    assert hits and hits[0].id == "f1"
    assert reloaded.list_chunks(source="handbook.md")[0]["dimension"] == 768
    assert reloaded.delete_source("handbook.md") == 1
    assert reloaded.count() == 1
