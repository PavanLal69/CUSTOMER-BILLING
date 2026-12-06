"""FastAPI application exposing the RAG pipeline.

Run locally:
    python -m uvicorn src.main:app --reload
    python -m src.main
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

if __package__ in (None, ""):  # Support `python src/main.py`.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src import __version__
from src.config import Settings
from src.embeddings import create_embedder
from src.generate import GeneratedAnswer, GroundedGenerator
from src.ingest import (
    SUPPORTED_EXTENSIONS,
    DocumentReadError,
    IngestReport,
    ingest_directory,
    ingest_file,
)
from src.rag_techniques import (
    TECHNIQUE_REGISTRY,
    contextualize_question,
    cosine_similarity,
    show_context,
)
from src.retrieve import EmptyKnowledgeBaseError, RetrievedChunk, Retriever, format_sources
from src.vector_store import create_vector_store

LOGGER = logging.getLogger(__name__)
_otel_provider_configured = False

FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"


# ---------------------------------------------------------------------------
# API schemas
# ---------------------------------------------------------------------------


MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def _safe_document_path(data_dir: Path, filename: str) -> Path:
    """Validate an uploaded or target document filename against traversal."""
    clean_name = Path(filename or "").name
    if (
        not clean_name
        or clean_name != filename
        or clean_name.startswith(".")
        or "/" in filename
        or "\\" in filename
    ):
        raise HTTPException(status_code=400, detail="Invalid document filename")
    if Path(clean_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type {Path(clean_name).suffix!r}. "
                f"Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            ),
        )
    base = data_dir.resolve()
    target = (base / clean_name).resolve()
    if target.parent != base:
        raise HTTPException(status_code=400, detail="Invalid document path")
    return target


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class QueryRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "How many PTO days do employees get?",
                "top_k": 4,
                "retrieval_mode": "hybrid",
            }
        }
    )

    question: str = Field(
        ...,
        min_length=2,
        max_length=2000,
        description="Natural-language question about the internal knowledge base.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional number of chunks to retrieve; defaults to TOP_K.",
    )
    retrieval_mode: Literal["simple", "hybrid"] | None = Field(
        default=None,
        description=(
            "Retrieval technique: 'simple' (NirDiamant simple_rag pure vector search) "
            "or 'hybrid' (vector + lexical rerank)."
        ),
    )
    history: list[ChatTurn] = Field(
        default_factory=list,
        max_length=20,
        description="Optional multi-turn conversation history (StepByStep-RAG ConvoRAG).",
    )

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("question must contain at least 2 non-whitespace characters")
        return cleaned


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    retrieval_mode: Literal["simple", "hybrid"] | None = None
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("question must contain at least 2 non-whitespace characters")
        return cleaned


class SimilarityRequest(BaseModel):
    text_a: str = Field(..., min_length=1, max_length=4000)
    text_b: str = Field(..., min_length=1, max_length=4000)

    @field_validator("text_a", "text_b")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be blank")
        return cleaned


class SimilarityResponse(BaseModel):
    text_a: str
    text_b: str
    similarity: float
    distance: float
    embedding_backend: str
    embedding_model: str
    dimension: int


class SourceOut(BaseModel):
    citation: int = Field(description="1-based citation number used in the answer.")
    id: str
    source: str
    title: str
    section: str
    chunk_index: int
    score: float
    vector_score: float
    lexical_score: float
    cited: bool = False
    text: str = Field(description="The retrieved chunk text, including its heading.")


class CitationOut(BaseModel):
    index: int
    source: str
    title: str
    section: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationOut]
    sources: list[SourceOut]
    model: str
    mode: str
    retrieval_mode: str = "hybrid"
    formatted_context: str = ""
    latency_ms: float
    warnings: list[str] = Field(default_factory=list)


class RetrieveResponse(BaseModel):
    question: str
    retrieval_mode: str
    top_k: int
    sources: list[SourceOut]
    formatted_context: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    ready: bool
    chunks: int
    documents: int
    embedding_backend: str
    embedding_model: str
    embedding_dimension: int | None = None
    vector_backend: str
    vector_store: str
    llm_provider: str
    llm_model: str
    retrieval_mode: str = "hybrid"
    chunking_strategy: str = "heading_aware"
    version: str


class SourceListResponse(BaseModel):
    count: int
    total: int
    limit: int
    offset: int
    sources: list[dict[str, Any]]


class ChunkListResponse(BaseModel):
    count: int
    total: int
    limit: int
    offset: int
    vector_backend: str
    vector_store: str
    embedding_backend: str
    embedding_model: str
    chunks: list[dict[str, Any]]


class DocumentUploadResponse(BaseModel):
    filename: str
    source: str
    bytes_written: int
    documents: int
    chunks: int
    embedding_backend: str
    embedding_model: str
    vector_backend: str
    chunking_strategy: str
    elapsed_ms: float


class WebVitalEvent(BaseModel):
    name: str = Field(pattern=r"^(CLS|INP|LCP|TTFB)$")
    value: float = Field(ge=0, le=600_000)
    rating: str = Field(pattern=r"^(good|needs-improvement|poor)$")
    id: str = Field(min_length=1, max_length=100)
    navigationType: str = Field(max_length=40)


class IngestRequest(BaseModel):
    reset: bool = Field(
        default=True,
        description="Clear the collection before indexing. Keep true for a clean rebuild.",
    )
    chunking_strategy: Literal["heading_aware", "recursive"] | None = Field(
        default=None,
        description="Optional override: 'heading_aware' or 'recursive' (RAG_Techniques).",
    )


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    embedding_backend: str
    embedding_model: str
    vector_backend: str
    store_location: str
    elapsed_ms: float
    reset: bool
    chunking_strategy: str = "heading_aware"
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Service layer
# ---------------------------------------------------------------------------


class RAGService:
    """Owns the embedder, vector store, retriever, and generator."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder = create_embedder(settings)
        self.store = create_vector_store(settings, self.embedder)
        self.retriever = Retriever(settings, self.store, self.embedder)
        self.generator = GroundedGenerator(settings)

    def _build_query_response(
        self,
        question: str,
        active_mode: str,
        chunks: list[RetrievedChunk],
        generated: GeneratedAnswer,
        started: float,
    ) -> QueryResponse:
        sources = format_sources(chunks)
        cited_numbers = set(generated.citations)
        for source in sources:
            source["cited"] = source["citation"] in cited_numbers

        by_index = {source["citation"]: source for source in sources}
        citation_details = [
            CitationOut(
                index=number,
                source=by_index[number]["source"],
                title=by_index[number]["title"],
                section=by_index[number]["section"],
            )
            for number in generated.citations
            if number in by_index
        ]

        return QueryResponse(
            question=question.strip(),
            answer=generated.text,
            citations=citation_details,
            sources=sources,
            model=generated.model,
            mode=generated.mode,
            retrieval_mode=active_mode,
            formatted_context=show_context(chunks),
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
            warnings=generated.warnings,
        )

    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        retrieval_mode: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> QueryResponse:
        started = time.perf_counter()
        active_mode = (retrieval_mode or self.settings.retrieval_mode).strip().lower()
        chunks = self.retriever.retrieve(
            question,
            top_k=top_k,
            retrieval_mode=active_mode,
            history=history,
        )
        generated = self.generator.generate(question, chunks, history=history)
        return self._build_query_response(question, active_mode, chunks, generated, started)

    def stream_answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        retrieval_mode: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> Iterator[str]:
        started = time.perf_counter()
        active_mode = (retrieval_mode or self.settings.retrieval_mode).strip().lower()
        effective_query = contextualize_question(question, history)
        chunks = self.retriever.retrieve(
            question,
            top_k=top_k,
            retrieval_mode=active_mode,
            history=history,
        )
        sources = format_sources(chunks)
        for source in sources:
            source["cited"] = False
        formatted_ctx = show_context(chunks)

        def _sse(event: str, data: dict[str, Any]) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=True)}\n\n"

        def _generator() -> Iterator[str]:
            yield _sse(
                "metadata",
                {
                    "question": question.strip(),
                    "effective_query": effective_query,
                    "retrieval_mode": active_mode,
                    "sources": sources,
                    "formatted_context": formatted_ctx,
                },
            )
            for item in self.generator.generate_stream(question, chunks, history=history):
                if item["event"] == "token":
                    yield _sse("token", {"delta": item["delta"]})
                elif item["event"] == "done":
                    response = self._build_query_response(
                        question, active_mode, chunks, item["answer"], started
                    )
                    yield _sse("done", response.model_dump())

        return _generator()

    def compare_similarity(self, text_a: str, text_b: str) -> SimilarityResponse:
        vectors = self.embedder.embed_documents([text_a, text_b])
        sim = cosine_similarity(vectors[0], vectors[1])
        return SimilarityResponse(
            text_a=text_a,
            text_b=text_b,
            similarity=round(sim, 6),
            distance=round(1.0 - sim, 6),
            embedding_backend=self.embedder.name,
            embedding_model=self.embedder.model_id,
            dimension=len(vectors[0]),
        )

    def retrieve_only(
        self,
        question: str,
        *,
        top_k: int | None = None,
        retrieval_mode: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> RetrieveResponse:
        started = time.perf_counter()
        active_mode = (retrieval_mode or self.settings.retrieval_mode).strip().lower()
        effective_k = top_k if top_k is not None else self.settings.top_k
        chunks = self.retriever.retrieve(
            question,
            top_k=effective_k,
            retrieval_mode=active_mode,
            history=history,
        )
        sources = format_sources(chunks)
        for source in sources:
            source["cited"] = False
        return RetrieveResponse(
            question=question.strip(),
            retrieval_mode=active_mode,
            top_k=effective_k,
            sources=sources,
            formatted_context=show_context(chunks),
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )

    def ingest(
        self,
        *,
        reset: bool = True,
        chunking_strategy: str | None = None,
    ) -> IngestResponse:
        active_settings = (
            self.settings.with_overrides(chunking_strategy=chunking_strategy)
            if chunking_strategy
            else self.settings
        )
        report: IngestReport = ingest_directory(
            active_settings,
            reset=reset,
            embedder=self.embedder,
            store=self.store,
        )
        return IngestResponse(**report.as_dict())

    def ingest_uploaded_file(self, path: Path, bytes_written: int) -> DocumentUploadResponse:
        report: IngestReport = ingest_file(
            path,
            self.settings,
            embedder=self.embedder,
            store=self.store,
        )
        return DocumentUploadResponse(
            filename=path.name,
            source=path.relative_to(self.settings.data_dir).as_posix(),
            bytes_written=bytes_written,
            documents=report.documents,
            chunks=report.chunks,
            embedding_backend=report.embedding_backend,
            embedding_model=report.embedding_model,
            vector_backend=report.vector_backend,
            chunking_strategy=report.chunking_strategy,
            elapsed_ms=report.elapsed_ms,
        )

    def health(self) -> HealthResponse:
        dimension: int | None = None
        try:
            chunks = self.store.count()
            source_count = self.store.source_count()
            if chunks > 0:
                sample = self.store.list_chunks(limit=1)
                if sample and sample[0].get("dimension"):
                    dimension = int(sample[0]["dimension"])
            if dimension is None and self.embedder.name == "hash":
                dimension = self.embedder.dimension
        except Exception:  # A broken store should surface as "not ready", not a 500.
            LOGGER.exception("Could not read vector-store health")
            chunks = 0
            source_count = 0
        return HealthResponse(
            status="ok",
            ready=chunks > 0,
            chunks=chunks,
            documents=source_count,
            embedding_backend=self.embedder.name,
            embedding_model=self.embedder.model_id,
            embedding_dimension=dimension,
            vector_backend=self.store.backend_name,
            vector_store=self.store.location,
            llm_provider=self.generator.provider,
            llm_model=self.generator.model,
            retrieval_mode=self.settings.retrieval_mode,
            chunking_strategy=self.settings.chunking_strategy,
            version=__version__,
        )


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app(settings: Settings | None = None) -> FastAPI:
    global _otel_provider_configured
    resolved_settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(
            level=getattr(logging, resolved_settings.log_level, logging.INFO),
            format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        )
        LOGGER.info(
            "Starting RAG API (embeddings=%s, vector=%s, llm=%s)",
            resolved_settings.embedding_backend,
            resolved_settings.vector_backend,
            resolved_settings.resolved_llm_provider,
        )
        app.state.service = RAGService(resolved_settings)
        try:
            yield
        finally:
            app.state.service.store.close()

    app = FastAPI(
        title="Northstar Labs RAG Knowledge Assistant",
        version=__version__,
        description=(
            "Retrieval-augmented question answering over the internal Northstar Labs "
            "handbook, security policy, travel policy, support playbook, and product FAQ. "
            "Answers include validated citations and the retrieved source texts."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )
    app.add_middleware(GZipMiddleware, minimum_size=500, compresslevel=5)

    @app.middleware("http")
    async def performance_headers(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["Server-Timing"] = f"app;dur={elapsed_ms:.1f}"
        if request.url.path.startswith("/app/"):
            asset_name = Path(request.url.path).name
            hashed_asset = bool(re.search(r"-[A-Za-z0-9_-]{8,}\.", asset_name))
            response.headers["Cache-Control"] = (
                "public, max-age=31536000, immutable" if hashed_asset else "no-cache"
            )
        if elapsed_ms >= 500:
            LOGGER.info(
                "slow_request method=%s path=%s status=%s duration_ms=%.1f",
                request.method,
                request.url.path,
                response.status_code,
                elapsed_ms,
            )
        return response

    if os.getenv("OTEL_ENABLED", "false").lower() in {"1", "true", "yes"}:
        try:
            from opentelemetry import trace
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

            if not _otel_provider_configured:
                traces_endpoint = os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
                has_otlp_endpoint = traces_endpoint or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
                if traces_endpoint:
                    exporter = OTLPSpanExporter(endpoint=traces_endpoint)
                elif has_otlp_endpoint:
                    exporter = OTLPSpanExporter()
                else:
                    exporter = ConsoleSpanExporter()
                provider = TracerProvider(
                    resource=Resource.create(
                        {"service.name": os.getenv("OTEL_SERVICE_NAME", "northstar-rag-api")}
                    )
                )
                provider.add_span_processor(BatchSpanProcessor(exporter))
                trace.set_tracer_provider(provider)
                _otel_provider_configured = True
            FastAPIInstrumentor.instrument_app(app)
        except ImportError:
            LOGGER.warning(
                "OTEL_ENABLED is set but OpenTelemetry instrumentation is not installed"
            )

    @app.exception_handler(EmptyKnowledgeBaseError)
    async def empty_store_handler(_: Request, exc: EmptyKnowledgeBaseError) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={
                "detail": str(exc),
                "hint": "POST /ingest or run `python -m src.ingest` first.",
            },
        )

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": "Northstar Labs RAG Knowledge Assistant",
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
            "sources": "/sources",
            "chunks": "/chunks",
            "techniques": "/techniques",
            "retrieve": "POST /retrieve",
            "query": "POST /query",
            "query_stream": "POST /query/stream",
            "similarity": "POST /similarity",
            "ingest": "POST /ingest",
            "upload": "POST /documents/upload",
        }
        if FRONTEND_DIST.exists():
            payload["ui"] = "/app/"
        return payload

    @app.get("/health", response_model=HealthResponse, tags=["operations"])
    def health(request: Request) -> HealthResponse:
        return request.app.state.service.health()

    @app.get("/techniques", tags=["rag"])
    def list_techniques(request: Request) -> dict[str, Any]:
        service: RAGService = request.app.state.service
        return {
            "active_retrieval_mode": service.settings.retrieval_mode,
            "active_chunking_strategy": service.settings.chunking_strategy,
            "supported_vector_backends": ["chroma", "faiss", "sqlite"],
            "supported_embedding_backends": [
                "sentence-transformers",
                "huggingface",
                "ollama",
                "hash",
            ],
            "techniques": TECHNIQUE_REGISTRY,
        }

    @app.get("/sources", response_model=SourceListResponse, tags=["knowledge base"])
    def list_sources(
        request: Request,
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> SourceListResponse:
        store = request.app.state.service.store
        sources = store.list_sources(limit=limit, offset=offset)
        return SourceListResponse(
            count=len(sources), total=store.source_count(), limit=limit, offset=offset, sources=sources
        )

    @app.get("/chunks", response_model=ChunkListResponse, tags=["knowledge base"])
    def list_chunks(
        request: Request,
        source: str | None = Query(default=None, description="Optional source filename filter"),
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> ChunkListResponse:
        service: RAGService = request.app.state.service
        chunks = service.store.list_chunks(limit=limit, offset=offset, source=source)
        total = service.store.chunk_count(source=source)
        return ChunkListResponse(
            count=len(chunks),
            total=total,
            limit=limit,
            offset=offset,
            vector_backend=service.store.backend_name,
            vector_store=service.store.location,
            embedding_backend=service.embedder.name,
            embedding_model=service.embedder.model_id,
            chunks=chunks,
        )

    @app.post("/metrics/web-vitals", status_code=202, include_in_schema=False)
    def receive_web_vitals(event: WebVitalEvent) -> dict[str, str]:
        LOGGER.info(
            "web_vital name=%s value=%s rating=%s navigation=%s event_id=%s",
            event.name,
            event.value,
            event.rating,
            event.navigationType,
            event.id,
        )
        return {"status": "accepted"}

    @app.post("/retrieve", response_model=RetrieveResponse, tags=["rag"])
    def retrieve(payload: RetrieveRequest, request: Request) -> RetrieveResponse:
        try:
            return request.app.state.service.retrieve_only(
                payload.question,
                top_k=payload.top_k,
                retrieval_mode=payload.retrieval_mode,
                history=[turn.model_dump() for turn in payload.history],
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/similarity", response_model=SimilarityResponse, tags=["rag"])
    def similarity(payload: SimilarityRequest, request: Request) -> SimilarityResponse:
        return request.app.state.service.compare_similarity(payload.text_a, payload.text_b)

    @app.post("/query", response_model=QueryResponse, tags=["rag"])
    def query(payload: QueryRequest, request: Request) -> QueryResponse:
        try:
            return request.app.state.service.answer(
                payload.question,
                top_k=payload.top_k,
                retrieval_mode=payload.retrieval_mode,
                history=[turn.model_dump() for turn in payload.history],
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/query/stream", tags=["rag"])
    def query_stream(payload: QueryRequest, request: Request) -> StreamingResponse:
        try:
            stream = request.app.state.service.stream_answer(
                payload.question,
                top_k=payload.top_k,
                retrieval_mode=payload.retrieval_mode,
                history=[turn.model_dump() for turn in payload.history],
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return StreamingResponse(
            stream,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/ingest", response_model=IngestResponse, tags=["knowledge base"])
    def ingest(payload: IngestRequest, request: Request) -> IngestResponse:
        try:
            return request.app.state.service.ingest(
                reset=payload.reset,
                chunking_strategy=payload.chunking_strategy,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("Ingestion endpoint failed")
            raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    @app.post("/documents/upload", response_model=DocumentUploadResponse, tags=["knowledge base"])
    async def upload_document(
        request: Request,
        file: UploadFile = File(...),
    ) -> DocumentUploadResponse:
        service: RAGService = request.app.state.service
        service.settings.ensure_directories()
        target = _safe_document_path(service.settings.data_dir, file.filename or "")
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit",
            )

        existed = target.exists()
        backup = target.read_bytes() if existed else None
        target.write_bytes(content)
        try:
            return service.ingest_uploaded_file(target, len(content))
        except (DocumentReadError, ValueError) as exc:
            if existed and backup is not None:
                target.write_bytes(backup)
            else:
                target.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            if existed and backup is not None:
                target.write_bytes(backup)
            else:
                target.unlink(missing_ok=True)
            LOGGER.exception("Document upload ingestion failed")
            raise HTTPException(status_code=500, detail=f"Upload ingestion failed: {exc}") from exc

    @app.delete("/documents/{filename}", tags=["knowledge base"])
    def delete_document(filename: str, request: Request) -> dict[str, Any]:
        service: RAGService = request.app.state.service
        target = _safe_document_path(service.settings.data_dir, filename)
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Document {filename!r} not found")
        source_rel = target.relative_to(service.settings.data_dir).as_posix()
        removed = service.store.delete_source(source_rel)
        target.unlink()
        return {"deleted": source_rel, "chunks_removed": removed}

    if FRONTEND_DIST.exists():
        app.mount("/app", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        log_level="info",
    )
