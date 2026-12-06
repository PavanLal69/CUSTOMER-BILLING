"""Persistent local vector stores.

ChromaDB and FAISS are the recommended production vector backends (matching the
foundational ``simple_rag`` setup). A SQLite + NumPy store is included as a
zero-extra-dependency persistent fallback so the app still runs cleanly in any
Python environment. All stores expose the exact same interface.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import re
import queue
import sqlite3
import threading
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class VectorRecord:
    """A chunk plus its embedding and scalar metadata."""

    id: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SearchHit:
    """A raw vector-store result."""

    id: str
    text: str
    metadata: dict[str, Any]
    score: float

    @property
    def source(self) -> str:
        return str(self.metadata.get("source", "unknown"))

    @property
    def title(self) -> str:
        return str(self.metadata.get("title", ""))

    @property
    def heading(self) -> str:
        return str(self.metadata.get("heading", ""))

    @property
    def chunk_index(self) -> int:
        try:
            return int(self.metadata.get("chunk_index", 0))
        except (TypeError, ValueError):
            return 0


class VectorStore(ABC):
    """Persistence interface used by ingestion and retrieval."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        ...

    @property
    @abstractmethod
    def location(self) -> str:
        ...

    @abstractmethod
    def count(self) -> int:
        ...

    @abstractmethod
    def add(self, records: list[VectorRecord]) -> int:
        ...

    @abstractmethod
    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]:
        ...

    @abstractmethod
    def reset(self) -> None:
        ...

    @abstractmethod
    def list_sources(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        ...

    @abstractmethod
    def source_count(self) -> int:
        ...

    @abstractmethod
    def list_chunks(
        self, limit: int = 50, offset: int = 0, source: str | None = None
    ) -> list[dict[str, Any]]:
        ...

    @abstractmethod
    def chunk_count(self, source: str | None = None) -> int:
        ...

    @abstractmethod
    def delete_source(self, source: str) -> int:
        ...

    def close(self) -> None:
        """Release resources. Most backends do not keep a connection open."""


def _clean_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep only Chroma-compatible scalar metadata values."""
    clean: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = json.dumps(value, ensure_ascii=True)
    return clean


def _slug(value: str, *, max_length: int = 60) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return (value or "docs")[:max_length]


def artifact_slug(settings, embedder) -> str:
    """A stable artifact name that changes when the embedding model changes."""
    raw = f"{settings.collection_name}:{embedder.name}:{embedder.model_id}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"{_slug(settings.collection_name, max_length=32)}-{_slug(embedder.name, max_length=20)}-{digest}"


class SQLiteVectorStore(VectorStore):
    """Persistent NumPy vector search backed by a single SQLite file.

    The sample corpus is tiny, so a full scan is fast and avoids a native
    dependency. The embeddings are stored as float32 BLOBs and scored with cosine
    similarity in NumPy.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connections: queue.LifoQueue[sqlite3.Connection] = queue.LifoQueue(maxsize=8)
        self._pool_slots = threading.BoundedSemaphore(8)
        self._closed = False
        self._init_schema()

    @property
    def backend_name(self) -> str:
        return "sqlite"

    @property
    def location(self) -> str:
        return str(self.path)

    @contextmanager
    def _connection(self):
        """Borrow an exclusive connection from the bounded SQLite pool."""
        self._pool_slots.acquire()
        try:
            connection = self._connections.get_nowait()
        except queue.Empty:
            try:
                connection = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
                connection.execute("PRAGMA busy_timeout = 30000")
            except Exception:
                self._pool_slots.release()
                raise
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            if self._closed:
                connection.close()
            else:
                self._connections.put(connection)
            self._pool_slots.release()

    def close(self) -> None:
        self._closed = True
        while True:
            try:
                self._connections.get_nowait().close()
            except queue.Empty:
                break

    def _init_schema(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    source TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    heading TEXT NOT NULL DEFAULT '',
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    doc_id TEXT NOT NULL DEFAULT '',
                    content_hash TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    embedding BLOB NOT NULL,
                    dimension INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_source_title ON chunks(source, title)"
            )

    def count(self) -> int:
        with self._connection() as connection:
            row = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0]) if row else 0

    def add(self, records: list[VectorRecord]) -> int:
        if not records:
            return 0
        rows: list[tuple[Any, ...]] = []
        for record in records:
            vector = np.asarray(record.embedding, dtype=np.float32).reshape(-1)
            if vector.size == 0:
                raise ValueError(f"Empty embedding for chunk {record.id}")
            metadata = _clean_metadata(record.metadata)
            rows.append(
                (
                    record.id,
                    record.text,
                    str(metadata.get("source", "unknown")),
                    str(metadata.get("title", "")),
                    str(metadata.get("heading", "")),
                    int(metadata.get("chunk_index", 0)),
                    str(metadata.get("doc_id", "")),
                    str(metadata.get("content_hash", "")),
                    json.dumps(metadata, ensure_ascii=True),
                    vector.tobytes(),
                    int(vector.size),
                )
            )
        with self._connection() as connection:
            connection.executemany(
                """
                INSERT OR REPLACE INTO chunks
                (id, text, source, title, heading, chunk_index, doc_id, content_hash,
                 metadata_json, embedding, dimension)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]:
        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        query_norm = float(np.linalg.norm(query))
        if query_norm == 0 or top_k <= 0:
            return []

        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, text, metadata_json, embedding, dimension
                FROM chunks
                """
            ).fetchall()

        scored: list[SearchHit] = []
        for chunk_id, text, metadata_json, blob, dimension in rows:
            if int(dimension) != query.size:
                continue
            vector = np.frombuffer(blob, dtype=np.float32)
            vector_norm = float(np.linalg.norm(vector))
            if vector_norm == 0:
                continue
            score = float(np.dot(query, vector) / (query_norm * vector_norm))
            metadata = json.loads(metadata_json) if metadata_json else {}
            scored.append(SearchHit(id=chunk_id, text=text, metadata=metadata, score=score))

        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:top_k]

    def reset(self) -> None:
        with self._connection() as connection:
            connection.execute("DELETE FROM chunks")

    def list_sources(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT source, title, COUNT(*) AS chunks
                FROM chunks
                GROUP BY source, title
                ORDER BY source
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [{"source": row[0], "title": row[1], "chunks": int(row[2])} for row in rows]

    def source_count(self) -> int:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM (SELECT source, title FROM chunks GROUP BY source, title)"
            ).fetchone()
        return int(row[0]) if row else 0

    def chunk_count(self, source: str | None = None) -> int:
        with self._connection() as connection:
            if source:
                row = connection.execute(
                    "SELECT COUNT(*) FROM chunks WHERE source = ?",
                    (source,),
                ).fetchone()
            else:
                row = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0]) if row else 0

    def list_chunks(
        self, limit: int = 50, offset: int = 0, source: str | None = None
    ) -> list[dict[str, Any]]:
        with self._connection() as connection:
            if source:
                rows = connection.execute(
                    """
                    SELECT id, text, source, title, heading, chunk_index, doc_id,
                           content_hash, dimension
                    FROM chunks
                    WHERE source = ?
                    ORDER BY source, chunk_index
                    LIMIT ? OFFSET ?
                    """,
                    (source, limit, offset),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT id, text, source, title, heading, chunk_index, doc_id,
                           content_hash, dimension
                    FROM chunks
                    ORDER BY source, chunk_index
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()
        return [
            {
                "id": row[0],
                "text": row[1],
                "source": row[2],
                "title": row[3],
                "heading": row[4],
                "chunk_index": int(row[5]),
                "doc_id": row[6],
                "content_hash": row[7],
                "dimension": int(row[8]),
                "char_count": len(row[1]),
            }
            for row in rows
        ]

    def delete_source(self, source: str) -> int:
        with self._connection() as connection:
            cursor = connection.execute("DELETE FROM chunks WHERE source = ?", (source,))
            return int(cursor.rowcount or 0)


class ChromaVectorStore(VectorStore):
    """ChromaDB persistent local collection using cosine distance."""

    def __init__(self, directory: Path, collection_name: str) -> None:
        try:
            import chromadb
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "chromadb is not installed. Install requirements.txt or set VECTOR_BACKEND=sqlite."
            ) from exc

        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(directory))
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def backend_name(self) -> str:
        return "chroma"

    @property
    def location(self) -> str:
        return str(self.directory)

    def count(self) -> int:
        try:
            return int(self._collection.count())
        except Exception:  # pragma: no cover - Chroma internals vary by version
            return 0

    def add(self, records: list[VectorRecord]) -> int:
        if not records:
            return 0
        try:
            metadatas = []
            for record in records:
                meta = _clean_metadata(record.metadata)
                meta["dimension"] = len(record.embedding)
                metadatas.append(meta)
            self._collection.upsert(
                ids=[record.id for record in records],
                documents=[record.text for record in records],
                metadatas=metadatas,
                embeddings=[record.embedding for record in records],
            )
        except Exception as exc:  # pragma: no cover - depends on Chroma version
            raise RuntimeError(
                "ChromaDB rejected the embeddings. This usually means the collection "
                "was created with a different embedding dimension. Run ingestion with "
                "--reset, or delete vector_store/chroma."
            ) from exc
        return len(records)

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]:
        total = self.count()
        if total == 0 or top_k <= 0:
            return []
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[SearchHit] = []
        for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
            # The collection is configured with cosine space, so distance = 1 - cosine.
            score = 1.0 - float(distance)
            hits.append(
                SearchHit(
                    id=str(chunk_id),
                    text=str(text or ""),
                    metadata=dict(metadata or {}),
                    score=score,
                )
            )
        return hits

    def reset(self) -> None:
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:  # pragma: no cover - collection may already be gone
            LOGGER.debug("Chroma collection %s did not exist during reset", self.collection_name)
        self._collection = self._get_or_create_collection()

    def list_sources(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        try:
            result = self._collection.get(include=["metadatas"], limit=100_000)
        except Exception:  # pragma: no cover
            return []
        counts: dict[tuple[str, str], int] = {}
        for metadata in result.get("metadatas") or []:
            metadata = metadata or {}
            key = (str(metadata.get("source", "unknown")), str(metadata.get("title", "")))
            counts[key] = counts.get(key, 0) + 1
        rows = [
            {"source": source, "title": title, "chunks": chunks}
            for (source, title), chunks in sorted(counts.items())
        ]
        return rows[offset : offset + limit]

    def source_count(self) -> int:
        return len(self.list_sources(limit=100_000))

    def chunk_count(self, source: str | None = None) -> int:
        if not source:
            return self.count()
        try:
            result = self._collection.get(where={"source": source}, include=[])
            return len(result.get("ids") or [])
        except Exception:  # pragma: no cover
            return 0

    def list_chunks(
        self, limit: int = 50, offset: int = 0, source: str | None = None
    ) -> list[dict[str, Any]]:
        try:
            kwargs: dict[str, Any] = {"include": ["documents", "metadatas"], "limit": 100_000}
            if source:
                kwargs["where"] = {"source": source}
            result = self._collection.get(**kwargs)
        except Exception:  # pragma: no cover
            return []

        ids = result.get("ids") or []
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        items: list[dict[str, Any]] = []
        for chunk_id, text, metadata in zip(ids, documents, metadatas):
            meta = dict(metadata or {})
            chunk_text = str(text or "")
            items.append(
                {
                    "id": str(chunk_id),
                    "text": chunk_text,
                    "source": str(meta.get("source", "unknown")),
                    "title": str(meta.get("title", "")),
                    "heading": str(meta.get("heading", "")),
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "doc_id": str(meta.get("doc_id", "")),
                    "content_hash": str(meta.get("content_hash", "")),
                    "dimension": int(meta.get("dimension", 0)),
                    "char_count": len(chunk_text),
                }
            )
        items.sort(key=lambda item: (item["source"], item["chunk_index"]))
        return items[offset : offset + limit]

    def delete_source(self, source: str) -> int:
        removed = self.chunk_count(source=source)
        if removed:
            self._collection.delete(where={"source": source})
        return removed


class FAISSVectorStore(VectorStore):
    """Persistent local FAISS cosine-similarity index + JSON chunk metadata store.

    Matches the ``FAISS`` vector store pattern in ``NirDiamant/RAG_Techniques``
    (``simple_rag.ipynb``) using ``IndexFlatIP`` over L2-normalized vectors.
    """

    def __init__(self, directory: Path) -> None:
        try:
            import faiss
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "faiss-cpu is not installed. Install requirements.txt or set VECTOR_BACKEND=sqlite."
            ) from exc

        self._faiss = faiss
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self._index_path = self.directory / "index.faiss"
        self._records_path = self.directory / "records.json"
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []
        self._vectors: list[list[float]] = []
        self._index = None
        self._load()

    def _load(self) -> None:
        if self._records_path.exists():
            payload = json.loads(self._records_path.read_text(encoding="utf-8"))
            self._records = list(payload.get("records", []))
            self._vectors = list(payload.get("vectors", []))
        if self._index_path.exists() and self._records:
            self._index = self._faiss.read_index(str(self._index_path))
        elif self._vectors:
            self._rebuild_index()

    @staticmethod
    def _normalize_matrix(vectors: list[list[float]]) -> np.ndarray:
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (matrix / norms).astype(np.float32)

    def _rebuild_index(self) -> None:
        if not self._vectors:
            self._index = None
            if self._index_path.exists():
                self._index_path.unlink()
            return
        matrix = self._normalize_matrix(self._vectors)
        index = self._faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        self._index = index
        self._faiss.write_index(index, str(self._index_path))

    def _persist(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._records_path.write_text(
            json.dumps({"records": self._records, "vectors": self._vectors}, ensure_ascii=True),
            encoding="utf-8",
        )
        self._rebuild_index()

    @property
    def backend_name(self) -> str:
        return "faiss"

    @property
    def location(self) -> str:
        return str(self.directory)

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def add(self, records: list[VectorRecord]) -> int:
        if not records:
            return 0
        with self._lock:
            existing_by_id = {item["id"]: idx for idx, item in enumerate(self._records)}
            for record in records:
                vector = np.asarray(record.embedding, dtype=np.float32).reshape(-1)
                if vector.size == 0:
                    raise ValueError(f"Empty embedding for chunk {record.id}")
                metadata = _clean_metadata(record.metadata)
                metadata["dimension"] = int(vector.size)
                entry = {"id": record.id, "text": record.text, "metadata": metadata}
                vec_list = vector.tolist()
                if record.id in existing_by_id:
                    pos = existing_by_id[record.id]
                    self._records[pos] = entry
                    self._vectors[pos] = vec_list
                else:
                    existing_by_id[record.id] = len(self._records)
                    self._records.append(entry)
                    self._vectors.append(vec_list)
            self._persist()
            return len(records)

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]:
        with self._lock:
            if not self._records or self._index is None or top_k <= 0:
                return []
            query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
            norm = float(np.linalg.norm(query))
            if norm == 0:
                return []
            query = (query / norm).astype(np.float32)
            k = min(top_k, len(self._records))
            scores, indices = self._index.search(query, k)
            hits: list[SearchHit] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._records):
                    continue
                item = self._records[int(idx)]
                hits.append(
                    SearchHit(
                        id=item["id"],
                        text=item["text"],
                        metadata=dict(item["metadata"]),
                        score=float(score),
                    )
                )
            return hits

    def reset(self) -> None:
        with self._lock:
            self._records = []
            self._vectors = []
            self._index = None
            if self._index_path.exists():
                self._index_path.unlink()
            if self._records_path.exists():
                self._records_path.unlink()

    def list_sources(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            counts: dict[tuple[str, str], int] = {}
            for item in self._records:
                meta = item.get("metadata", {})
                key = (str(meta.get("source", "unknown")), str(meta.get("title", "")))
                counts[key] = counts.get(key, 0) + 1
            rows = [
                {"source": source, "title": title, "chunks": count}
                for (source, title), count in sorted(counts.items())
            ]
            return rows[offset : offset + limit]

    def source_count(self) -> int:
        return len(self.list_sources(limit=100_000))

    def chunk_count(self, source: str | None = None) -> int:
        with self._lock:
            if not source:
                return len(self._records)
            return sum(
                1 for item in self._records if item.get("metadata", {}).get("source") == source
            )

    def list_chunks(
        self, limit: int = 50, offset: int = 0, source: str | None = None
    ) -> list[dict[str, Any]]:
        with self._lock:
            items: list[dict[str, Any]] = []
            for item in self._records:
                meta = item.get("metadata", {})
                item_source = str(meta.get("source", "unknown"))
                if source and item_source != source:
                    continue
                chunk_text = str(item.get("text", ""))
                items.append(
                    {
                        "id": str(item["id"]),
                        "text": chunk_text,
                        "source": item_source,
                        "title": str(meta.get("title", "")),
                        "heading": str(meta.get("heading", "")),
                        "chunk_index": int(meta.get("chunk_index", 0)),
                        "doc_id": str(meta.get("doc_id", "")),
                        "content_hash": str(meta.get("content_hash", "")),
                        "dimension": int(meta.get("dimension", 0)),
                        "char_count": len(chunk_text),
                    }
                )
            items.sort(key=lambda entry: (entry["source"], entry["chunk_index"]))
            return items[offset : offset + limit]

    def delete_source(self, source: str) -> int:
        with self._lock:
            kept_records: list[dict[str, Any]] = []
            kept_vectors: list[list[float]] = []
            removed = 0
            for rec, vec in zip(self._records, self._vectors):
                if rec.get("metadata", {}).get("source") == source:
                    removed += 1
                else:
                    kept_records.append(rec)
                    kept_vectors.append(vec)
            if removed:
                self._records = kept_records
                self._vectors = kept_vectors
                self._persist()
            return removed


def create_vector_store(settings, embedder) -> VectorStore:
    """Create the configured persistent store, falling back cleanly in auto mode."""
    backend = settings.vector_backend.strip().lower()
    slug = artifact_slug(settings, embedder)

    if backend in {"sqlite", "sqlite3"}:
        return SQLiteVectorStore(settings.vector_dir / f"rag-{slug}.sqlite3")

    if backend in {"faiss", "faiss-cpu"}:
        if importlib.util.find_spec("faiss") is None:
            raise RuntimeError(
                "VECTOR_BACKEND=faiss requires faiss-cpu. Install requirements.txt "
                "or set VECTOR_BACKEND=sqlite."
            )
        return FAISSVectorStore(settings.vector_dir / "faiss" / slug)

    if backend in {"chroma", "chromadb"}:
        if importlib.util.find_spec("chromadb") is None:
            raise RuntimeError(
                "VECTOR_BACKEND=chroma requires chromadb. Install requirements.txt "
                "or set VECTOR_BACKEND=sqlite."
            )
        return ChromaVectorStore(settings.vector_dir / "chroma", slug)

    if backend == "auto":
        if importlib.util.find_spec("chromadb") is not None:
            try:
                LOGGER.info("Using ChromaDB persistent vector store")
                return ChromaVectorStore(settings.vector_dir / "chroma", slug)
            except Exception as exc:  # pragma: no cover - environment dependent
                LOGGER.warning("ChromaDB unavailable (%s); trying fallback store", exc)
        if importlib.util.find_spec("faiss") is not None:
            try:
                LOGGER.info("Using FAISS persistent vector store")
                return FAISSVectorStore(settings.vector_dir / "faiss" / slug)
            except Exception as exc:  # pragma: no cover - environment dependent
                LOGGER.warning("FAISS unavailable (%s); falling back to SQLite", exc)
        LOGGER.warning(
            "chromadb/faiss not installed; using the persistent SQLite vector store. "
            "Install requirements.txt for Chroma/FAISS."
        )
        return SQLiteVectorStore(settings.vector_dir / f"rag-{slug}.sqlite3")

    raise ValueError(
        f"Unknown VECTOR_BACKEND={settings.vector_backend!r}. Use auto, chroma, faiss, or sqlite."
    )
