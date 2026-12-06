# System Architecture & RAG Pipeline Guide

This document explains how the **Northstar Labs RAG Knowledge Q&A System** works end-to-end, how the FastAPI backend connects to the RAG pipeline, how [`NirDiamant/RAG_Techniques`](https://github.com/NirDiamant/RAG_Techniques) (`simple_rag.ipynb` + `helper_functions.py`) and [`gurucharanmk/StepByStep-RAG`](https://github.com/gurucharanmk/StepByStep-RAG) (`CosineExplorer`, `ConvoRAG`, `RAGStream`, Ollama embeddings) are implemented, and exactly what is stored inside `vector_store/`.

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph ClientLayer["Client & UI Layer"]
        UI["React + Vite App (/app/)<br/>Inbox · Feedback · Customers · Knowledge Q&A"]
        API_Client["HTTP / Swagger (/docs) / curl / Scripts"]
    end

    subgraph FastAPI["FastAPI Backend (src/main.py)"]
        Middleware["CORS + GZip + Server-Timing + Optional OTel"]
        Routes["Endpoints:<br/>GET /health · GET /sources · GET /chunks · GET /techniques<br/>POST /query · POST /query/stream · POST /retrieve · POST /similarity<br/>POST /ingest · POST /documents/upload · DELETE /documents/{filename}"]
        Service["RAGService (app.state.service)"]
    end

    subgraph RAGPipeline["RAG Core Modules (src/)"]
        Tech["src/rag_techniques.py<br/>replace_t_with_space · recursive_split_text · cosine_similarity<br/>contextualize_question · show_context · SimpleRAGPipeline"]
        Ingest["src/ingest.py<br/>Load (.md, .txt, .pdf) · Normalize · Chunk"]
        Embed["src/embeddings.py<br/>SentenceTransformers / HF Transformers / Ollama / Hash"]
        Retrieve["src/retrieve.py<br/>ConvoRAG Contextualize + Simple or Hybrid Search"]
        Generate["src/generate.py<br/>Grounded Prompt · SSE Stream · Citation Validator · Extractor"]
    end

    subgraph Storage["Persistent Storage"]
        Docs[("data/sample_docs/<br/>.md / .txt / .pdf")]
        VectorDB[("vector_store/<br/>ChromaDB / FAISS / SQLite")]
    end

    subgraph LLM["Generative LLM Providers"]
        Ollama["Local Ollama (127.0.0.1:11434/v1)"]
        Cloud["DeepSeek / OpenAI / Ollama Cloud / Custom"]
        Offline["Deterministic Extractive Fallback"]
    end

    UI --> Middleware
    API_Client --> Middleware
    Middleware --> Routes
    Routes --> Service

    Service --> Ingest
    Service --> Retrieve
    Service --> Generate
    Service --> VectorDB

    Docs --> Ingest
    Ingest --> Tech
    Ingest --> Embed
    Embed --> VectorDB

    Retrieve --> Embed
    Retrieve --> VectorDB
    Retrieve --> Tech
    Generate --> Ollama
    Generate --> Cloud
    Generate --> Offline
```

---

## 2. Document Ingestion Flowchart (`src/ingest.py` & `POST /ingest`)

```mermaid
flowchart TD
    Start(["Start: python -m src.ingest OR POST /ingest OR POST /documents/upload"])
    Load["Load files from data/sample_docs/<br/>(.md, .markdown, .txt, .pdf via pypdf)"]
    Clean["normalize_text():<br/>Normalize CRLF/NBSP + replace_t_with_space()"]
    Strategy{"CHUNKING_STRATEGY?"}
    Heading["heading_aware:<br/>Track Markdown # heading stack<br/>Prepend heading path + overlapping windows (900 / 150)"]
    Recursive["recursive (RAG_Techniques simple_rag):<br/>recursive_split_text() hierarchical separators"]
    Meta["Build TextChunk + Metadata:<br/>id, source, title, heading, chunk_index, doc_id, content_hash, char_count"]
    EmbedBatch["Embed chunks in batches (EMBEDDING_BATCH_SIZE=32)<br/>SentenceTransformers -> HF Transformers -> Hash (768d)"]
    ResetCheck{"reset=True or single file?"}
    ResetStore["store.reset() or store.delete_source(source)"]
    Persist["store.add(records) -> Persist to vector_store/"]
    Report(["Return IngestReport (documents, chunks, backend, elapsed_ms)"])

    Start --> Load --> Clean --> Strategy
    Strategy -- "heading_aware" --> Heading --> Meta
    Strategy -- "recursive" --> Recursive --> Meta
    Meta --> EmbedBatch --> ResetCheck
    ResetCheck -- "Yes" --> ResetStore --> Persist
    ResetCheck -- "No" --> Persist
    Persist --> Report
```

---

## 3. Query, Retrieval & Generation Flowchart (`POST /query` & `POST /retrieve`)

```mermaid
flowchart TD
    Req(["POST /query {question, top_k, retrieval_mode}"])
    Validate{"Valid question?<br/>(stripped len >= 2)"}
    Err422(["422 Unprocessable Entity"])
    CountCheck{"store.count() > 0?"}
    Err409(["409 Conflict: EmptyKnowledgeBaseError"])
    EmbedQ["Embed query using same Embedder<br/>(embedder.embed_query(question))"]
    ModeCheck{"retrieval_mode?"}
    SimpleMode["simple (NirDiamant simple_rag):<br/>store.search(query_vec, top_k)<br/>Pure cosine similarity ranking"]
    HybridMode["hybrid:<br/>store.search(query_vec, max(12, top_k*3))<br/>Blend vector cosine + lexical_score()"]
    FormatCtx["show_context(chunks) + format_context(chunks)<br/>Numbered passages [1]..[K]"]
    ProviderCheck{"LLM provider available?"}
    CallLLM["POST {base_url}/chat/completions<br/>temperature=0, strict citation prompt"]
    LLMSuccess{"HTTP 200 & valid JSON?"}
    ValidateCites["parse_citations(): validate [n] in 1..K<br/>Warn if missing or out-of-range"]
    Fallback["Offline Extractive Fallback:<br/>Score sentences by query overlap, add [n] citations<br/>or refuse if insufficient overlap"]
    Resp(["Return QueryResponse:<br/>answer, citations, sources, formatted_context, mode, warnings, latency_ms"])

    Req --> Validate
    Validate -- "No" --> Err422
    Validate -- "Yes" --> CountCheck
    CountCheck -- "No" --> Err409
    CountCheck -- "Yes" --> EmbedQ --> ModeCheck
    ModeCheck -- "simple" --> SimpleMode --> FormatCtx
    ModeCheck -- "hybrid" --> HybridMode --> FormatCtx
    FormatCtx --> ProviderCheck
    ProviderCheck -- "offline" --> Fallback --> Resp
    ProviderCheck -- "ollama / deepseek / openai / ollama-cloud" --> CallLLM --> LLMSuccess
    LLMSuccess -- "Yes" --> ValidateCites --> Resp
    LLMSuccess -- "No (timeout/refused)" --> Fallback
```

---

## 4. Backend-to-RAG Sequence Diagram

```mermaid
sequenceDiagram
    actor User
    participant UI as React UI (/app/)
    participant API as FastAPI (src/main.py)
    participant Svc as RAGService
    participant Emb as Embedder (src/embeddings.py)
    participant DB as VectorStore (src/vector_store.py)
    participant Ret as Retriever (src/retrieve.py)
    participant Gen as GroundedGenerator (src/generate.py)
    participant LLM as Ollama / OpenAI / DeepSeek

    Note over API,Svc: App Startup (lifespan)
    API->>Svc: RAGService(Settings.from_env())
    Svc->>Emb: create_embedder(settings)
    Svc->>DB: create_vector_store(settings, embedder)
    Svc->>Ret: Retriever(settings, store, embedder)
    Svc->>Gen: GroundedGenerator(settings)

    User->>UI: Submits question + mode (simple/hybrid)
    UI->>API: POST /query {question, top_k, retrieval_mode}
    API->>Svc: service.answer(question, top_k, retrieval_mode)
    Svc->>Ret: retrieve(question, top_k, retrieval_mode)
    Ret->>DB: count()
    Ret->>Emb: embed_query(question)
    Emb-->>Ret: float32 vector
    Ret->>DB: search(query_embedding, candidates)
    DB-->>Ret: top SearchHit records
    Ret-->>Svc: ranked list[RetrievedChunk]
    Svc->>Gen: generate(question, chunks)
    Gen->>LLM: POST /chat/completions (numbered CONTEXT + rules)
    alt LLM reachable
        LLM-->>Gen: answer text with [1], [2] citations
        Gen->>Gen: parse_citations() validation
    else Offline or provider unreachable
        Gen->>Gen: _extractive_answer() cited sentence extraction
    end
    Gen-->>Svc: GeneratedAnswer
    Svc-->>API: QueryResponse (answer, citations, sources, formatted_context)
    API-->>UI: 200 OK JSON + Server-Timing header
    UI-->>User: Render answer, clickable [1] citations, and source chunks
```

---

## 5. What Is Stored in the RAG System (`vector_store/`)

Depending on `VECTOR_BACKEND` (`auto`, `chroma`, `faiss`, `sqlite`), `vector_store/` persists one of three interchangeable storage artifacts:

| Backend | Location under `vector_store/` | Storage Format |
| --- | --- | --- |
| **SQLite + NumPy** (zero-dep persistent fallback) | `rag-<collection>-<embedder>-<hash8>.sqlite3` | Single SQLite WAL database with float32 `BLOB` vectors |
| **ChromaDB** (`VECTOR_BACKEND=chroma`) | `chroma/` | Persistent HNSW cosine collection (`metadata={"hnsw:space": "cosine"}`) |
| **FAISS** (`VECTOR_BACKEND=faiss`) | `faiss/<collection>-<embedder>-<hash8>/` | `index.faiss` (`IndexFlatIP` normalized vectors) + `records.json` |

### Stored Chunk Schema (SQLite `chunks` table & shared metadata)

Every ingested chunk stores:

| Column / Field | Type | Description |
| --- | --- | --- |
| `id` | `TEXT PRIMARY KEY` | Deterministic ID `<doc_id[:16]>-<chunk_index:04d>-<sha256[:12]>` |
| `text` | `TEXT` | Chunk content (with heading prefix in `heading_aware` mode) |
| `source` | `TEXT` | Relative source filename inside `data/sample_docs/` (e.g. `company-handbook.md`) |
| `title` | `TEXT` | Extracted H1 document title (e.g. `Northstar Labs Employee Handbook`) |
| `heading` | `TEXT` | Full Markdown heading breadcrumb (e.g. `Employee Handbook > 3. Paid time off (PTO)`) |
| `chunk_index` | `INTEGER` | Zero-based sequential chunk number within the source document |
| `doc_id` | `TEXT` | 24-char SHA-256 hex digest of `source` |
| `content_hash` | `TEXT` | Full 64-char SHA-256 digest of the chunk `text` |
| `metadata_json` | `TEXT` | JSON scalar metadata (`char_count`, `chunking_strategy`, etc.) |
| `embedding` | `BLOB` / Vector | L2-normalized `float32` vector (`384` dims for `all-MiniLM-L6-v2`, `768` dims for `hash-ngrams-768`) |
| `dimension` | `INTEGER` | Vector dimension (`384` or `768`) |

You can inspect live stored records anytime via `GET /chunks` or inside the **Knowledge Q&A** tab in `/app/`.
