"""Embedding backends.

The production path uses an open-source Hugging Face embedding model
(``sentence-transformers/all-MiniLM-L6-v2`` by default), loaded either through
``sentence-transformers`` or directly via ``transformers`` + ``torch`` mean
pooling. The hashing backend is a deterministic fallback for offline
environments and CI so ingestion, retrieval, the API, and tests remain fully
operational without a network connection.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

LOGGER = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#._'-]*")

_STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does doing for from
    get gets got had has have having he her here hers him his how i if in into is
    it its just me more most my no not of on or our ours out over own same she
    should so some such than that the their theirs them then there these they
    this those to too under up us very was we were what when where which while
    who whom why will with would you your yours
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokenizer used by the fallback embedder and lexical rerank."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        cleaned = raw.rstrip("._'-")
        if cleaned:
            tokens.append(cleaned)
    return tokens


def content_tokens(text: str) -> list[str]:
    """Return tokens with common English stopwords removed."""
    return [token for token in tokenize(text) if token not in _STOPWORDS and len(token) > 1]


class Embedder(ABC):
    """Small interface shared by all embedding backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable backend name used in vector-store artifact names."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Human-readable model identifier."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Embedding dimension."""

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of documents."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query. Backends may override this for efficiency."""
        return self.embed_documents([text])[0]


class HashingEmbedder(Embedder):
    """Deterministic feature-hashing embedder with word, bigram, and char features.

    This is not a neural model. It exists so the project works offline and so the
    test suite never depends on downloading a model. The hybrid lexical reranker in
    ``retrieve.py`` compensates for some of its limitations.
    """

    def __init__(self, dimension: int = 768) -> None:
        if dimension < 64:
            raise ValueError("Hashing dimension must be at least 64")
        self._dimension = dimension

    @property
    def name(self) -> str:
        return "hash"

    @property
    def model_id(self) -> str:
        return f"hash-ngrams-{self._dimension}"

    @property
    def dimension(self) -> int:
        return self._dimension

    @staticmethod
    def _feature_vector(text: str, dimension: int) -> np.ndarray:
        vector = np.zeros(dimension, dtype=np.float32)
        tokens = tokenize(text)
        content = [token for token in tokens if token not in _STOPWORDS and len(token) > 1]

        features: list[tuple[str, float]] = []
        for index, token in enumerate(content):
            features.append((f"w:{token}", 1.0))
            if index + 1 < len(content):
                features.append((f"b:{token}_{content[index + 1]}", 0.65))
            if len(token) >= 5:
                padded = f"^{token}$"
                for start in range(len(padded) - 3):
                    features.append((f"c:{padded[start:start + 4]}", 0.22))

        for feature, weight in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % dimension
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[bucket] += sign * weight

        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        else:
            # A zero vector is invalid for cosine search; keep a tiny deterministic
            # direction so empty/degenerate text is still representable.
            vector[0] = 1.0
        return vector

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._feature_vector(text, self._dimension).tolist() for text in texts]


class SentenceTransformerEmbedder(Embedder):
    """Local Hugging Face embedding model loaded through Sentence Transformers.

    The model is loaded lazily so importing the app or running unit tests with the
    hashing backend does not trigger a download.
    """

    def __init__(self, model_id: str, *, device: str | None = None, batch_size: int = 32) -> None:
        self._model_id = model_id
        self._device = device
        self._batch_size = batch_size
        self._model = None

    @property
    def name(self) -> str:
        return "sentence-transformers"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        model = self._load()
        dimension = model.get_sentence_embedding_dimension()
        if dimension is None:
            raise RuntimeError(f"Could not determine embedding dimension for {self._model_id}")
        return int(dimension)

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "sentence-transformers is not installed. Run "
                "`pip install -r requirements.txt`, or set EMBEDDING_BACKEND=hash "
                "for the offline fallback."
            ) from exc

        LOGGER.info("Loading embedding model %s (first run may download it)", self._model_id)
        try:
            self._model = SentenceTransformer(self._model_id, device=self._device)
        except Exception as exc:  # pragma: no cover - network/model dependent
            raise RuntimeError(
                f"Could not load embedding model {self._model_id!r}. Check network access "
                "to Hugging Face, or set EMBEDDING_BACKEND=hash for an offline fallback."
            ) from exc
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        vectors = model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32).tolist()


class HuggingFaceTransformersEmbedder(Embedder):
    """Open-source Hugging Face encoder using ``transformers`` + ``torch`` directly.

    Computes attention-masked mean pooling followed by L2 normalization so
    Sentence-Transformers models such as ``sentence-transformers/all-MiniLM-L6-v2``
    work natively even when the ``sentence-transformers`` wrapper is absent.
    """

    def __init__(self, model_id: str, *, device: str | None = None, batch_size: int = 32) -> None:
        self._model_id = model_id
        self._device = device
        self._batch_size = max(1, batch_size)
        self._tokenizer = None
        self._model = None
        self._torch = None

    @property
    def name(self) -> str:
        return "huggingface"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        _, model, _ = self._load()
        hidden_size = getattr(getattr(model, "config", None), "hidden_size", None)
        if hidden_size is None:
            raise RuntimeError(f"Could not determine embedding dimension for {self._model_id}")
        return int(hidden_size)

    def _load(self):
        if self._tokenizer is not None and self._model is not None and self._torch is not None:
            return self._tokenizer, self._model, self._torch
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "transformers and torch are required for EMBEDDING_BACKEND=huggingface."
            ) from exc

        LOGGER.info("Loading Hugging Face model %s (first run may download it)", self._model_id)
        try:
            tokenizer = AutoTokenizer.from_pretrained(self._model_id)
            model = AutoModel.from_pretrained(self._model_id)
            device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device)
            model.eval()
        except Exception as exc:  # pragma: no cover - network/model dependent
            raise RuntimeError(
                f"Could not load Hugging Face embedding model {self._model_id!r}. "
                "Check network access/local cache, or set EMBEDDING_BACKEND=hash."
            ) from exc

        self._tokenizer = tokenizer
        self._model = model
        self._torch = torch
        return self._tokenizer, self._model, self._torch

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        tokenizer, model, torch = self._load()
        device = next(model.parameters()).device
        vectors: list[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, len(texts), self._batch_size):
                batch = list(texts[start : start + self._batch_size])
                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                outputs = model(**encoded)
                token_embeddings = outputs.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
                summed = torch.sum(token_embeddings * mask, dim=1)
                counts = torch.clamp(mask.sum(dim=1), min=1e-9)
                pooled = summed / counts
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.append(normalized.cpu().numpy().astype(np.float32))

        merged = np.vstack(vectors) if len(vectors) > 1 else vectors[0]
        return merged.tolist()


class OllamaEmbedder(Embedder):
    """Local Ollama embedding client (matching ``StepByStep-RAG`` / ``nomic-embed-text``).

    Calls ``POST {base_url}/api/embed`` (batch-capable) and normalizes output vectors
    to unit L2 length for cosine similarity search.
    """

    def __init__(
        self,
        model_id: str = "nomic-embed-text",
        *,
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 30.0,
    ) -> None:
        self._model_id = model_id
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._dimension: int | None = None

    @property
    def name(self) -> str:
        return "ollama"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            vec = self.embed_query("dimension probe")
            self._dimension = len(vec)
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        import httpx
        from urllib.parse import urlparse

        endpoint = f"{self._base_url}/api/embed"
        trust_env = urlparse(endpoint).hostname not in {"127.0.0.1", "localhost", "::1"}
        with httpx.Client(timeout=self._timeout, trust_env=trust_env) as client:
            response = client.post(
                endpoint,
                json={"model": self._model_id, "input": list(texts)},
            )
        if response.status_code >= 400:
            raise RuntimeError(
                f"Ollama embeddings failed (HTTP {response.status_code}): {response.text[:250]}"
            )
        payload = response.json()
        raw_vectors = payload.get("embeddings")
        if not raw_vectors:
            raise RuntimeError("Ollama /api/embed response did not contain 'embeddings'")
        matrix = np.asarray(raw_vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        normalized = matrix / norms
        self._dimension = int(normalized.shape[1])
        return normalized.tolist()


def _has_transformers_stack() -> bool:
    return (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("torch") is not None
    )


def _is_hf_model_cached(model_id: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_id, "config.json")
        return isinstance(cached, str)
    except Exception:
        return False


def _is_hf_hub_reachable() -> bool:
    import os

    if os.getenv("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}:
        return False
    try:
        import httpx

        with httpx.Client(timeout=2.0) as client:
            response = client.head(
                "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/config.json",
                follow_redirects=True,
            )
            return response.status_code < 400
    except Exception:
        return False


def create_embedder(settings) -> Embedder:
    """Create the embedding backend selected by configuration.

    ``auto`` prefers Sentence Transformers, then direct Hugging Face
    ``transformers`` + ``torch`` when the model can be loaded locally or
    downloaded, falling back cleanly to ``HashingEmbedder`` when offline.
    """
    backend = settings.embedding_backend.strip().lower()

    if backend in {"hash", "hashing", "fallback"}:
        return HashingEmbedder()

    if backend == "ollama":
        model_id = settings.embedding_model
        if model_id == "sentence-transformers/all-MiniLM-L6-v2":
            model_id = "nomic-embed-text"
        return OllamaEmbedder(
            model_id=model_id,
            base_url=getattr(settings, "ollama_base_url", "http://127.0.0.1:11434"),
        )

    if backend in {"sentence-transformers", "sentence_transformers", "st"}:
        if importlib.util.find_spec("sentence_transformers") is None:
            raise RuntimeError(
                "EMBEDDING_BACKEND=sentence-transformers requires the "
                "sentence-transformers package. Install requirements.txt or use "
                "EMBEDDING_BACKEND=huggingface or EMBEDDING_BACKEND=hash."
            )
        return SentenceTransformerEmbedder(
            settings.embedding_model,
            batch_size=settings.embedding_batch_size,
        )

    if backend in {"hf", "huggingface", "transformers"}:
        if importlib.util.find_spec("sentence_transformers") is not None:
            return SentenceTransformerEmbedder(
                settings.embedding_model,
                batch_size=settings.embedding_batch_size,
            )
        if _has_transformers_stack():
            return HuggingFaceTransformersEmbedder(
                settings.embedding_model,
                batch_size=settings.embedding_batch_size,
            )
        raise RuntimeError(
            "EMBEDDING_BACKEND=huggingface requires sentence-transformers or "
            "transformers + torch. Install requirements.txt or use EMBEDDING_BACKEND=hash."
        )

    if backend == "auto":
        if importlib.util.find_spec("sentence_transformers") is not None:
            if not _is_hf_model_cached(settings.embedding_model) and not _is_hf_hub_reachable():
                LOGGER.warning(
                    "Sentence Transformers model %s is not cached and Hugging Face is unreachable; "
                    "using deterministic hashing embeddings.",
                    settings.embedding_model,
                )
                return HashingEmbedder()
            embedder = SentenceTransformerEmbedder(
                settings.embedding_model,
                batch_size=settings.embedding_batch_size,
            )
            try:
                embedder._load()
                LOGGER.info("Using Sentence Transformers embedding model %s", settings.embedding_model)
                return embedder
            except Exception as exc:  # pragma: no cover - offline/cache miss
                LOGGER.warning(
                    "Sentence Transformers model %s unavailable (%s); falling back to hash",
                    settings.embedding_model,
                    exc,
                )
                return HashingEmbedder()

        if _has_transformers_stack():
            if not _is_hf_model_cached(settings.embedding_model) and not _is_hf_hub_reachable():
                LOGGER.warning(
                    "Hugging Face model %s is not cached and Hugging Face is unreachable; "
                    "using deterministic hashing embeddings.",
                    settings.embedding_model,
                )
                return HashingEmbedder()
            embedder_hf = HuggingFaceTransformersEmbedder(
                settings.embedding_model,
                batch_size=settings.embedding_batch_size,
            )
            try:
                embedder_hf._load()
                LOGGER.info("Using Hugging Face Transformers model %s", settings.embedding_model)
                return embedder_hf
            except Exception as exc:  # pragma: no cover - offline/cache miss
                LOGGER.warning(
                    "Hugging Face model %s unavailable (%s); falling back to hash",
                    settings.embedding_model,
                    exc,
                )
                return HashingEmbedder()

        LOGGER.warning(
            "Neither sentence-transformers nor transformers+torch is available; "
            "using deterministic hashing embeddings. Install requirements.txt for "
            "semantic retrieval."
        )
        return HashingEmbedder()

    raise ValueError(
        f"Unknown EMBEDDING_BACKEND={settings.embedding_backend!r}. "
        "Use auto, sentence-transformers, huggingface, ollama, or hash."
    )
