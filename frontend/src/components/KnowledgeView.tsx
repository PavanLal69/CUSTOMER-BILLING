import {
  ArrowUp,
  BookOpen,
  Database,
  FileText,
  Layers,
  RefreshCw,
  Search,
  Trash2,
  Upload,
} from 'lucide-react'
import { memo, useCallback, useEffect, useRef, useState } from 'react'
import {
  askKnowledge,
  deleteDocument,
  getChunks,
  getSources,
  retrieveKnowledge,
  triggerIngest,
  uploadDocument,
  type ChunkingStrategy,
  type RagAnswer,
  type RagChunksPage,
  type RagHealth,
  type RagRetrieveResult,
  type RagSourceRow,
  type RetrievalMode,
} from '../api'
import { assistantSuggestions } from '../data'

interface KnowledgeViewProps {
  health: RagHealth | null
  onRefreshHealth: () => Promise<void>
  onNotify: (message: string) => void
}

const CORE_SAMPLE_DOCS = new Set([
  'company-handbook.md',
  'customer-support-playbook.md',
  'expense-and-travel-policy.md',
  'information-security-policy.md',
  'orbit-product-faq.md',
])

export const KnowledgeView = memo(function KnowledgeView({
  health,
  onRefreshHealth,
  onNotify,
}: KnowledgeViewProps) {
  const [question, setQuestion] = useState('')
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>('simple')
  const [topK, setTopK] = useState(4)
  const [chunkingStrategy, setChunkingStrategy] = useState<ChunkingStrategy>('heading_aware')

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [answer, setAnswer] = useState<RagAnswer | null>(null)
  const [retrieveOnly, setRetrieveOnly] = useState<RagRetrieveResult | null>(null)
  const [showContextBox, setShowContextBox] = useState(false)

  const [sources, setSources] = useState<RagSourceRow[]>([])
  const [selectedSource, setSelectedSource] = useState<string | null>(null)
  const [chunksPage, setChunksPage] = useState<RagChunksPage | null>(null)
  const [loadingStore, setLoadingStore] = useState(false)
  const [ingesting, setIngesting] = useState(false)
  const [uploading, setUploading] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const loadStoreContents = useCallback(async (sourceFilter: string | null) => {
    setLoadingStore(true)
    try {
      const [sourcesRes, chunksRes] = await Promise.all([
        getSources(100, 0),
        getChunks(sourceFilter, 40, 0),
      ])
      setSources(sourcesRes.sources)
      setChunksPage(chunksRes)
    } catch (reason) {
      onNotify(reason instanceof Error ? reason.message : 'Could not inspect vector store.')
    } finally {
      setLoadingStore(false)
    }
  }, [onNotify])

  useEffect(() => {
    void loadStoreContents(selectedSource)
  }, [loadStoreContents, selectedSource])

  const runAsk = async (prompt = question) => {
    const clean = prompt.trim()
    if (!clean || loading) return
    setQuestion(clean)
    setLoading(true)
    setError(null)
    setRetrieveOnly(null)
    try {
      const result = await askKnowledge(clean, { topK, retrievalMode })
      setAnswer(result)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'RAG query failed.')
    } finally {
      setLoading(false)
    }
  }

  const runRetrieveOnly = async () => {
    const clean = question.trim()
    if (!clean || loading) return
    setLoading(true)
    setError(null)
    setAnswer(null)
    try {
      const result = await retrieveKnowledge(clean, { topK, retrievalMode })
      setRetrieveOnly(result)
      setShowContextBox(true)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Retrieval failed.')
    } finally {
      setLoading(false)
    }
  }

  const handleIngest = async () => {
    setIngesting(true)
    try {
      const report = await triggerIngest(true, chunkingStrategy)
      await onRefreshHealth()
      await loadStoreContents(selectedSource)
      onNotify(
        `Re-indexed ${report.chunks} chunks from ${report.documents} docs (${report.chunking_strategy}).`,
      )
    } catch (reason) {
      onNotify(reason instanceof Error ? reason.message : 'Ingestion failed.')
    } finally {
      setIngesting(false)
    }
  }

  const handleUpload = async (file: File | undefined) => {
    if (!file) return
    setUploading(true)
    try {
      const result = await uploadDocument(file)
      await onRefreshHealth()
      setSelectedSource(result.source)
      await loadStoreContents(result.source)
      onNotify(`Uploaded and indexed ${result.filename} (${result.chunks} chunks).`)
    } catch (reason) {
      onNotify(reason instanceof Error ? reason.message : 'Upload failed.')
    } finally {
      setUploading(false)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  const handleDelete = async (filename: string) => {
    try {
      const result = await deleteDocument(filename)
      await onRefreshHealth()
      if (selectedSource === filename) setSelectedSource(null)
      await loadStoreContents(selectedSource === filename ? null : selectedSource)
      onNotify(`Deleted ${result.deleted} (${result.chunks_removed} chunks removed).`)
    } catch (reason) {
      onNotify(reason instanceof Error ? reason.message : 'Delete failed.')
    }
  }

  const activeSources = answer?.sources ?? retrieveOnly?.sources ?? []
  const activeContext = answer?.formatted_context ?? retrieveOnly?.formatted_context ?? ''

  return (
    <section className="cx-rag-workspace" aria-label="Knowledge Q&A and Vector Store Inspector">
      <div className="cx-rag-column cx-rag-column--qa">
        <header className="cx-rag-head">
          <div>
            <span className="cx-eyebrow">Basic RAG Application · NirDiamant/RAG_Techniques</span>
            <h1>Internal Knowledge Q&amp;A</h1>
            <p>
              Ask questions over the indexed knowledge base using either Simple RAG (pure cosine
              similarity) or Hybrid RAG (vector + lexical rerank).
            </p>
          </div>
          <div className="cx-rag-controls">
            <label className="cx-rag-select">
              <span>Technique</span>
              <select
                value={retrievalMode}
                onChange={(e) => setRetrievalMode(e.target.value as RetrievalMode)}
              >
                <option value="simple">Simple RAG (Vector)</option>
                <option value="hybrid">Hybrid RAG (Vector + Lexical)</option>
              </select>
            </label>
            <label className="cx-rag-select">
              <span>Top K</span>
              <select value={topK} onChange={(e) => setTopK(Number(e.target.value))}>
                <option value={2}>2 chunks</option>
                <option value={4}>4 chunks</option>
                <option value={6}>6 chunks</option>
              </select>
            </label>
          </div>
        </header>

        <div className="cx-rag-askbox">
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                void runAsk()
              }
            }}
            rows={3}
            placeholder="Ask anything in the documents — e.g. What is the first response time for a P1 ticket?"
            aria-label="Ask the RAG pipeline"
          />
          <div className="cx-rag-askbox__foot">
            <div className="cx-rag-suggestions">
              {assistantSuggestions.map((item) => (
                <button
                  key={item}
                  type="button"
                  className="cx-ai__suggestion"
                  onClick={() => void runAsk(item)}
                >
                  {item}
                </button>
              ))}
            </div>
            <div className="cx-rag-askbox__actions">
              <button
                type="button"
                className="cx-secondary-button"
                onClick={() => void runRetrieveOnly()}
                disabled={question.trim().length < 2 || loading}
              >
                <Search size={13} strokeWidth={1.8} aria-hidden />
                Retrieve Only
              </button>
              <button
                type="button"
                className="cx-primary-button"
                onClick={() => void runAsk()}
                disabled={question.trim().length < 2 || loading}
              >
                <ArrowUp size={14} strokeWidth={2} aria-hidden />
                {loading ? 'Running...' : 'Ask RAG'}
              </button>
            </div>
          </div>
        </div>

        {error && (
          <div className="cx-ai__error" role="alert">
            <strong>Query failed</strong>
            <span>{error}</span>
          </div>
        )}

        {(answer || retrieveOnly) && (
          <div className="cx-rag-results">
            {answer && (
              <article className="cx-panel cx-rag-answer-card">
                <div className="cx-panel__head">
                  <span>
                    <BookOpen size={13} strokeWidth={1.8} aria-hidden /> Generated Answer
                  </span>
                  <span className="cx-rag-meta">
                    {answer.retrieval_mode ?? retrievalMode} · {answer.model} · {Math.round(answer.latency_ms)} ms
                  </span>
                </div>
                <p className="cx-rag-answer-text">{answer.answer}</p>
                {answer.warnings.length > 0 && (
                  <p className="cx-ai__warning">{answer.warnings[0]}</p>
                )}
              </article>
            )}

            <article className="cx-panel">
              <div className="cx-panel__head">
                <span>Retrieved Context Chunks ({activeSources.length})</span>
                {activeContext && (
                  <button
                    type="button"
                    className="cx-text-button"
                    onClick={() => setShowContextBox((v) => !v)}
                  >
                    {showContextBox ? 'Hide prompt context' : 'Show prompt context'}
                  </button>
                )}
              </div>

              {showContextBox && activeContext && (
                <pre className="cx-rag-context-pre">{activeContext}</pre>
              )}

              <div className="cx-rag-hits">
                {activeSources.map((src) => (
                  <div className="cx-rag-hit" key={src.id}>
                    <div className="cx-rag-hit__head">
                      <span className="cx-source__index">{src.citation}</span>
                      <strong>{src.source}</strong>
                      <span className="cx-rag-hit__section">{src.section}</span>
                      <span className="cx-rag-hit__scores">
                        score {src.score.toFixed(3)} · vec {src.vector_score.toFixed(3)} · lex{' '}
                        {src.lexical_score.toFixed(3)}
                      </span>
                    </div>
                    <p className="cx-rag-hit__text">{src.text}</p>
                  </div>
                ))}
              </div>
            </article>
          </div>
        )}
      </div>

      <aside className="cx-rag-column cx-rag-column--store" aria-label="Vector database inspector">
        <div className="cx-panel">
          <div className="cx-panel__head">
            <span>
              <Database size={13} strokeWidth={1.8} aria-hidden /> What&apos;s Stored in RAG
            </span>
            <span className="cx-rag-meta">{health?.ready ? 'Ready' : 'Empty'}</span>
          </div>
          <dl className="cx-signal">
            <div>
              <dt>Vector DB</dt>
              <dd>{chunksPage?.vector_backend ?? health?.vector_backend ?? '—'}</dd>
            </div>
            <div>
              <dt>Embedder</dt>
              <dd>
                {health?.embedding_backend ?? '—'} ({health?.embedding_dimension ?? '—'}d)
              </dd>
            </div>
            <div>
              <dt>Documents</dt>
              <dd>{health?.documents ?? sources.length}</dd>
            </div>
            <div>
              <dt>Stored chunks</dt>
              <dd>{health?.chunks ?? chunksPage?.total ?? 0}</dd>
            </div>
            <div>
              <dt>LLM backend</dt>
              <dd>
                {health?.llm_provider ?? '—'} · {health?.llm_model ?? '—'}
              </dd>
            </div>
          </dl>
          <p className="cx-rag-store-path" title={chunksPage?.vector_store ?? health?.vector_store}>
            {chunksPage?.vector_store ?? health?.vector_store ?? ''}
          </p>
        </div>

        <div className="cx-panel">
          <div className="cx-panel__head">
            <span>
              <Upload size={13} strokeWidth={1.8} aria-hidden /> Ingest &amp; Upload
            </span>
          </div>
          <div className="cx-rag-ingest-controls">
            <label className="cx-rag-select">
              <span>Chunking</span>
              <select
                value={chunkingStrategy}
                onChange={(e) => setChunkingStrategy(e.target.value as ChunkingStrategy)}
              >
                <option value="heading_aware">Heading-aware (Markdown)</option>
                <option value="recursive">Recursive (simple_rag)</option>
              </select>
            </label>
            <div className="cx-rag-btn-row">
              <input
                ref={fileInputRef}
                type="file"
                accept=".md,.markdown,.txt,.pdf"
                hidden
                onChange={(e) => void handleUpload(e.target.files?.[0])}
              />
              <button
                type="button"
                className="cx-secondary-button"
                disabled={uploading}
                onClick={() => fileInputRef.current?.click()}
              >
                <Upload size={13} strokeWidth={1.8} aria-hidden />
                {uploading ? 'Uploading...' : 'Upload .md/.txt/.pdf'}
              </button>
              <button
                type="button"
                className="cx-primary-button"
                disabled={ingesting}
                onClick={() => void handleIngest()}
              >
                <RefreshCw size={13} strokeWidth={1.8} aria-hidden />
                {ingesting ? 'Indexing...' : 'Re-index'}
              </button>
            </div>
          </div>
        </div>

        <div className="cx-panel">
          <div className="cx-panel__head">
            <span>
              <FileText size={13} strokeWidth={1.8} aria-hidden /> Indexed Files ({sources.length})
            </span>
            {selectedSource && (
              <button
                type="button"
                className="cx-text-button"
                onClick={() => setSelectedSource(null)}
              >
                Show all
              </button>
            )}
          </div>
          <div className="cx-rag-sources-list">
            {sources.map((row) => (
              <div
                key={row.source}
                className="cx-rag-source-row"
                data-active={selectedSource === row.source || undefined}
              >
                <button
                  type="button"
                  className="cx-rag-source-row__btn"
                  onClick={() =>
                    setSelectedSource(selectedSource === row.source ? null : row.source)
                  }
                >
                  <strong>{row.source}</strong>
                  <span>{row.chunks} chunks</span>
                </button>
                {!CORE_SAMPLE_DOCS.has(row.source) && (
                  <button
                    type="button"
                    className="cx-icon-button"
                    aria-label={`Delete ${row.source}`}
                    onClick={() => void handleDelete(row.source)}
                  >
                    <Trash2 size={13} strokeWidth={1.8} />
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>

        <div className="cx-panel">
          <div className="cx-panel__head">
            <span>
              <Layers size={13} strokeWidth={1.8} aria-hidden /> Stored Chunks (
              {chunksPage?.total ?? 0})
            </span>
            <span className="cx-rag-meta">{loadingStore ? 'Loading...' : selectedSource ?? 'All'}</span>
          </div>
          <div className="cx-rag-chunks-list">
            {(chunksPage?.chunks ?? []).map((chunk) => (
              <div className="cx-rag-chunk" key={chunk.id}>
                <div className="cx-rag-chunk__head">
                  <strong>
                    {chunk.source} · #{chunk.chunk_index}
                  </strong>
                  <span>
                    {chunk.char_count} chars · {chunk.dimension}d
                  </span>
                </div>
                <div className="cx-rag-chunk__section">{chunk.heading}</div>
                <p className="cx-rag-chunk__text">{chunk.text}</p>
              </div>
            ))}
          </div>
        </div>
      </aside>
    </section>
  )
})
