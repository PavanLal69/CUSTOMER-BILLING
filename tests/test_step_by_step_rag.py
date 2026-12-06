from __future__ import annotations

import json
import math
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from src.config import Settings
from src.embeddings import OllamaEmbedder, create_embedder
from src.generate import GroundedGenerator, build_messages
from src.main import create_app
from src.rag_techniques import contextualize_question, cosine_similarity
from src.retrieve import RetrievedChunk


def _chunk(text: str, *, heading: str = "Handbook > PTO", index: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        id=f"c-{index}",
        text=text,
        source="handbook.md",
        title="Handbook",
        heading=heading,
        chunk_index=index,
        score=0.88,
        vector_score=0.85,
        lexical_score=0.90,
        metadata={"source": "handbook.md"},
    )


def test_cosine_similarity_math_and_validation() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 1.0], [-1.0, -1.0]) == pytest.approx(-1.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert cosine_similarity([3.0, 4.0], [6.0, 8.0]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 2.0], [1.0])


def test_contextualize_question_resolves_followups() -> None:
    history = [
        {"role": "user", "content": "How many weeks of parental leave do primary caregivers get?"},
        {"role": "assistant", "content": "Primary caregivers receive 16 weeks. [1]"},
    ]
    assert contextualize_question("What about secondary caregivers?", history) == (
        "How many weeks of parental leave do primary caregivers get? What about secondary caregivers?"
    )
    standalone = "What is the exact maximum hotel expense limit in India before taxes are applied?"
    assert contextualize_question(standalone, history) == standalone


def test_build_messages_includes_recent_history() -> None:
    history = [
        {"role": "user", "content": "How many PTO days?"},
        {"role": "assistant", "content": "20 days per year. [1]"},
    ]
    messages = build_messages(
        "How many carry over?",
        [_chunk("Employees may carry over at most 5 days.")],
        history=history,
    )
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1]["content"] == "How many PTO days?"
    assert "CONTEXT:" in messages[3]["content"]


def test_ollama_embedder_normalizes_vectors(monkeypatch) -> None:
    class DummyRes:
        status_code = 200

        def json(self) -> dict[str, object]:
            return {"embeddings": [[3.0, 4.0], [0.0, 5.0]]}

    class DummyClient:
        def __init__(self, *, timeout: float, trust_env: bool = True) -> None:
            assert trust_env is False

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def post(self, endpoint: str, json: dict):
            assert endpoint == "http://127.0.0.1:11434/api/embed"
            return DummyRes()

    monkeypatch.setattr("httpx.Client", DummyClient)
    settings = Settings(embedding_backend="ollama", vector_backend="sqlite")
    embedder = create_embedder(settings)
    assert isinstance(embedder, OllamaEmbedder)
    assert embedder.model_id == "nomic-embed-text"

    vecs = embedder.embed_documents(["hello", "world"])
    assert len(vecs) == 2
    assert math.isclose(vecs[0][0], 0.6, rel_tol=1e-5)
    assert math.isclose(vecs[0][1], 0.8, rel_tol=1e-5)
    assert embedder.dimension == 2


def test_generate_stream_offline_and_llm_sse(monkeypatch) -> None:
    offline = GroundedGenerator(
        Settings(llm_provider="offline", embedding_backend="hash", vector_backend="sqlite")
    )
    events = list(
        offline.generate_stream(
            "How many PTO days?",
            [_chunk("Eligible employees receive 20 days of paid time off (PTO).")],
        )
    )
    tokens = [e["delta"] for e in events if e["event"] == "token"]
    done = [e["answer"] for e in events if e["event"] == "done"][0]
    assert "".join(tokens).strip() == done.text
    assert done.citations == [1]

    class DummyStreamResp:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def iter_lines(self) -> Iterator[str]:
            yield 'data: {"choices":[{"delta":{"content":"Employees get "},"finish_reason":null}]}'
            yield 'data: {"choices":[{"delta":{"content":"20 days. [1]"},"finish_reason":"stop"}]}'
            yield "data: [DONE]"

    class DummyStreamClient:
        def __init__(self, *, timeout: float, trust_env: bool = True) -> None:
            assert trust_env is False

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def stream(self, method: str, endpoint: str, json: dict, headers: dict):
            assert json["stream"] is True
            return DummyStreamResp()

    monkeypatch.setattr("src.generate.httpx.Client", DummyStreamClient)
    online = GroundedGenerator(
        Settings(
            llm_provider="ollama",
            llm_base_url="http://127.0.0.1:11434/v1",
            embedding_backend="hash",
            vector_backend="sqlite",
        )
    )
    llm_events = list(
        online.generate_stream(
            "How many PTO days?",
            [_chunk("Eligible employees receive 20 days of paid time off (PTO).")],
        )
    )
    llm_done = [e["answer"] for e in llm_events if e["event"] == "done"][0]
    assert llm_done.mode == "llm:ollama"
    assert llm_done.text == "Employees get 20 days. [1]"
    assert llm_done.citations == [1]


def test_similarity_convo_and_stream_api_endpoints(settings: Settings) -> None:
    app = create_app(settings)
    with TestClient(app) as client:
        ingest_res = client.post("/ingest", json={"reset": True})
        assert ingest_res.status_code == 200

        sim_res = client.post(
            "/similarity",
            json={"text_a": "paid time off days", "text_b": "paid time off days"},
        )
        assert sim_res.status_code == 200
        assert sim_res.json()["similarity"] == pytest.approx(1.0)
        assert sim_res.json()["dimension"] == 768

        convo_res = client.post(
            "/query",
            json={
                "question": "How many days carry over?",
                "history": [
                    {"role": "user", "content": "How many PTO days do employees get?"},
                    {"role": "assistant", "content": "Eligible employees receive 20 days of PTO. [1]"},
                ],
            },
        )
        assert convo_res.status_code == 200
        assert "5 days" in convo_res.json()["answer"]

        with client.stream(
            "POST",
            "/query/stream",
            json={"question": "How many PTO days do employees get?", "top_k": 3},
        ) as stream_res:
            assert stream_res.status_code == 200
            raw = "".join(stream_res.iter_text())
        assert "event: metadata" in raw
        assert "event: token" in raw
        assert "event: done" in raw
        done_line = [line for line in raw.splitlines() if line.startswith("data:")][-1]
        done_payload = json.loads(done_line[5:].strip())
        assert "20 days" in done_payload["answer"]
        assert done_payload["citations"]
