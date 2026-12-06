import {
  ArrowUp,
  BookOpen,
  Compass,
  Database,
  FileText,
  Layers,
  MessageSquare,
  RefreshCw,
  Search,
  Trash2,
  Upload,
} from 'lucide-react'
import { memo, useCallback, useEffect, useRef, useState } from 'react'
import {
  compareSimilarity,
  deleteDocument,
  getChunks,
  getSources,
  retrieveKnowledge,
  streamKnowledge,
  triggerIngest,
  uploadDocument,
  type ChatTurn,
  type ChunkingStrategy,
  type RagAnswer,
  type RagChunksPage,
  type RagHealth,
  type RagRetrieveResult,
  type RagSimilarityResult,
  type RagSource,
  type RagSourceRow,
  type RetrievalMode,
} from '../api'
import { assistantSuggestions } from '../data'

interface KnowledgeViewProps {
  health: RagHealth | null
  onRefreshHealth: () => Promise<void>
  onNotify: (message: string) => void
}

interface ConversationMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  streaming?: boolean
  answer?: RagAnswer
  sources?: RagSource[]
  formattedContext?: string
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
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>('hybrid')
  const [topK, setTopK] = useState(4)
  const [chunkingStrategy, setChunkingStrategy] = useState<ChunkingStrategy>('heading_aware')

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [messages, setMessages] = useState<ConversationMessage[]>([])
  const [retrieveOnly, setRetrieveOnly] = useState<RagRetrieveResult | null>(null)
  const [showContextBox, setShowContextBox] = useState(false)

  const [simA, setSimA] = useState('How many vacation days do employees receive?')
  const [simB, setSimB] = useState('Eligible employees get 20 days of paid time off per year.')
  const [simResult, setSimResult] = useState<RagSimilarityResult | null>(null)
  const [simLoading, setSimLoading] = useState(false)

  const [sources, setSources] = useState<RagSourceRow[]>([])
  const [selectedSource, setSelectedSource] = useState<string | null>(null)
  const [chunksPage, setChunksPage] = useState<RagChunksPage | null>(null)
  const [loadingStore, setLoadingStore] = useState(false)
  const [ingesting, setIngesting] = useState(false)
  const [uploading, setUploading] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const loadStoreContents = useCallback(
    async (sourceFilter: string | null) => {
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
    },
    [onNotify],
  )

  useEffect(() => {
    void loadStoreContents(selectedSource)
  }, [loadStoreContents, selectedSource])

  const runAsk = async (prompt = question) => {
    const clean = prompt.trim()
    if (clean.length < 2 || loading) return

    const history: ChatTurn[] = messages
      .filter((m) => !m.streaming && m.content.trim())
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content }))

    const userMsgId = `u-${Date.now()}`
    const botMsgId = `a-${Date.now() + 1}`

    setQuestion('')
    setLoading(true)
    setError(null)
    setRetrieveOnly(null)
    setMessages((prev) => [
      ...prev,
      { id: userMsgId, role: 'user', content: clean },
      { id: botMsgId, role: 'assistant', content: '', streaming: true },
    ])

    try {
      const finalAnswer = await streamKnowledge(clean, {
        topK,
        retrievalMode,
        history,
        onMetadata: (meta) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === botMsgId
                ? { ...m, sources: meta.sources, formattedContext: meta.formatted_context }
                : m,
            ),
          )
        },
        onToken: (delta) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === botMsgId ? { ...m, content: `${m.content}${delta}` } : m,
            ),
          )
        },
      })
      setMessages((prev) =>
        prev.map((m) =>
          m.id === botMsgId
            ? {
                ...m,
                content: finalAnswer.answer,
                streaming: false,
                answer: finalAnswer,
                sources: finalAnswer.sources,
                formattedContext: finalAnswer.formatted_context,
              }
            : m,
        ),
      )
    } catch (reason) {
      setMessages((prev) => prev.filter((m) => m.id !== botMsgId))
      setError(reason instanceof Error ? reason.message : 'RAG query failed.')
    } finally {
      setLoading(false)
    }
  }

  const runRetrieveOnly = async () => {
    const clean = question.trim()
    if (clean.length < 2 || loading) return
    const history: ChatTurn[] = messages
      .filter((m) => !m.streaming && m.content.trim())
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content }))
    setLoading(true)
    setError(null)
    try {
      const result = await retrieveKnowledge(clean, { topK, retrievalMode, history })
      setRetrieveOnly(result)
      setShowContextBox(true)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Retrieval failed.')
    } finally {
      setLoading(false)
    }
  }

  const runSimilarity = async () => {
    if (!simA.trim() || !simB.trim() || simLoading) return
    setSimLoading(true)
    try {
      setSimResult(await compareSimilarity(simA, simB))
    } catch (reason) {
      onNotify(reason instanceof Error ? reason.message : 'Similarity check failed.')
    } finally {
      setSimLoading(false)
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

  const latestAssistant = [...messages].reverse().find((m) => m.role === 'assistant')
  const activeSources = retrieveOnly?.sources ?? latestAssistant?.sources ?? []
  const activeContext = retrieveOnly?.formatted_context ?? latestAssistant?.formattedContext ?? ''

  return (
    <section className="cx-rag-workspace" aria-label="Knowledge Q&A and Vector Store Inspector">
      <div className="cx-rag-column cx-rag-column--qa">
        <header className="cx-rag-head">
          <div>
            <span className="cx-eyebrow">
              SimpleRAG · ConvoRAG · RAGStream (RAG_Techniques + StepByStep-RAG)
            </span>
            <h1>Internal Knowledge Q&amp;A</h1>
            <p>
              Multi-turn conversational RAG with real-time token streaming, follow-up query
              contextualization, and selectable Simple vs. Hybrid retrieval.
            </p>
          </div>
          <div className="cx-rag-controls">
            <label className="cx-rag-select">
              <span>Technique</span>
              <select
                value={retrievalMode}
                onChange={(e) => setRetrievalMode(e.target.value as RetrievalMode)}
              >
                <option value="hybrid">Hybrid RAG (Vector + Lexical)</option>
                <option value="simple">Simple RAG (Pure Vector)</option>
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
            rows={2}
            placeholder="Ask a question or follow-up (e.g. 'How many PTO days?' then 'How many carry over?')..."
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
              {messages.length > 0 && (
                <button
                  type="button"
                  className="cx-text-button"
                  onClick={() => {
                    setMessages([])
                    setRetrieveOnly(null)
                  }}
                >
                  Clear chat
                </button>
              )}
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
                {loading ? 'Streaming...' : 'Ask RAG'}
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

        {messages.length > 0 && (
          <div className="cx-rag-chat-thread" aria-live="polite">
            {messages.map((msg) => (
              <article
                key={msg.id}
                className={`cx-panel cx-rag-chat-msg ${msg.role === 'user' ? 'cx-rag-chat-msg--user' : 'cx-rag-answer-card'}`}
              >
                <div className="cx-panel__head">
                  <span>
                    {msg.role === 'user' ? (
                      <>
                        <MessageSquare size={13} strokeWidth={1.8} aria-hidden /> You
                      </>
                    ) : (
                      <>
                        <BookOpen size={13} strokeWidth={1.8} aria-hidden /> Knowledge Assistant
                      </>
                    )}
                  </span>
                  {msg.answer && (
                    <span className="cx-rag-meta">
                      {msg.answer.retrieval_mode ?? retrievalMode} · {msg.answer.model} ·{' '}
                      {Math.round(msg.answer.latency_ms)} ms
                    </span>
                  )}
                  {msg.streaming && <span className="cx-rag-meta">Streaming tokens...</span>}
                </div>
                <p className="cx-rag-answer-text">{msg.content || '...'}</p>
                {msg.answer?.warnings && msg.answer.warnings.length > 0 && (
                  <p className="cx-ai__warning">{msg.answer.warnings[0]}</p>
                )}
              </article>
            ))}
          </div>
        )}

        {activeSources.length > 0 && (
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
              <Compass size={13} strokeWidth={1.8} aria-hidden /> CosineExplorer (Similarity)
            </span>
            {simResult && (
              <span className="cx-rag-meta">cos {simResult.similarity.toFixed(4)}</span>
            )}
          </div>
          <div className="cx-rag-ingest-controls">
            <input
              type="text"
              className="cx-rag-input"
              value={simA}
              onChange={(e) => setSimA(e.target.value)}
              aria-label="Similarity text A"
              placeholder="First sentence..."
            />
            <input
              type="text"
              className="cx-rag-input"
              value={simB}
              onChange={(e) => setSimB(e.target.value)}
              aria-label="Similarity text B"
              placeholder="Second sentence..."
            />
            <button
              type="button"
              className="cx-secondary-button"
              disabled={simLoading || !simA.trim() || !simB.trim()}
              onClick={() => void runSimilarity()}
            >
              {simLoading ? 'Computing...' : 'Compare Cosine Similarity'}
            </button>
            {simResult && (
              <div className="cx-rag-sim-result">
                Similarity: <strong>{(simResult.similarity * 100).toFixed(1)}%</strong> (
                {simResult.similarity.toFixed(4)} · {simResult.dimension}d{' '}
                {simResult.embedding_backend})
              </div>
            )}
          </div>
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
            <span className="cx-rag-meta">
              {loadingStore ? 'Loading...' : selectedSource ?? 'All'}
            </span>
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
