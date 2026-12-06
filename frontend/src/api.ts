export type RetrievalMode = 'simple' | 'hybrid'
export type ChunkingStrategy = 'heading_aware' | 'recursive'

export interface ChatTurn {
  role: 'user' | 'assistant'
  content: string
}

export interface RagSimilarityResult {
  text_a: string
  text_b: string
  similarity: number
  distance: number
  embedding_backend: string
  embedding_model: string
  dimension: number
}

export interface RagStreamMetadata {
  question: string
  effective_query: string
  retrieval_mode: string
  sources: RagSource[]
  formatted_context: string
}

export interface RagCitation {
  index: number
  source: string
  title: string
  section: string
}

export interface RagSource extends RagCitation {
  citation: number
  id: string
  chunk_index: number
  score: number
  vector_score: number
  lexical_score: number
  cited: boolean
  text: string
}

export interface RagAnswer {
  question: string
  answer: string
  citations: RagCitation[]
  sources: RagSource[]
  model: string
  mode: string
  retrieval_mode?: string
  formatted_context?: string
  latency_ms: number
  warnings: string[]
}

export interface RagRetrieveResult {
  question: string
  retrieval_mode: string
  top_k: number
  sources: RagSource[]
  formatted_context: string
  latency_ms: number
}

export interface RagHealth {
  status: string
  ready: boolean
  chunks: number
  documents: number
  embedding_backend: string
  embedding_model: string
  embedding_dimension?: number | null
  vector_backend: string
  vector_store: string
  llm_provider: string
  llm_model: string
  retrieval_mode?: string
  chunking_strategy?: string
  version: string
}

export interface RagSourceRow {
  source: string
  title: string
  chunks: number
}

export interface RagSourcesPage {
  count: number
  total: number
  limit: number
  offset: number
  sources: RagSourceRow[]
}

export interface RagStoredChunk {
  id: string
  text: string
  source: string
  title: string
  heading: string
  chunk_index: number
  doc_id: string
  content_hash: string
  dimension: number
  char_count: number
}

export interface RagChunksPage {
  count: number
  total: number
  limit: number
  offset: number
  vector_backend: string
  vector_store: string
  embedding_backend: string
  embedding_model: string
  chunks: RagStoredChunk[]
}

export interface RagIngestReport {
  documents: number
  chunks: number
  embedding_backend: string
  embedding_model: string
  vector_backend: string
  store_location: string
  elapsed_ms: number
  reset: boolean
  chunking_strategy: string
  warnings: string[]
}

export interface RagUploadResponse {
  filename: string
  source: string
  bytes_written: number
  documents: number
  chunks: number
  embedding_backend: string
  embedding_model: string
  vector_backend: string
  chunking_strategy: string
  elapsed_ms: number
}

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? ''
const HEALTH_TTL_MS = 8_000

let healthCache: { at: number; value: RagHealth } | null = null
let healthInFlight: Promise<RagHealth> | null = null
const queryInFlight = new Map<string, Promise<RagAnswer>>()

async function parseError(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: string; hint?: string }
    return [body.detail, body.hint].filter(Boolean).join(' ') || `Request failed (${response.status})`
  } catch {
    return `Request failed (${response.status})`
  }
}

/** Deduplicate identical in-flight questions; the UI still guards its button. */
export function askKnowledge(
  question: string,
  options?: { topK?: number; retrievalMode?: RetrievalMode; history?: ChatTurn[] },
): Promise<RagAnswer> {
  const clean = question.trim()
  const topK = options?.topK ?? 4
  const retrievalMode = options?.retrievalMode
  const history = options?.history ?? []
  const key = `${clean.toLowerCase()}::${topK}::${retrievalMode ?? 'default'}::${history.length}`
  const existing = queryInFlight.get(key)
  if (existing) return existing

  const body: Record<string, unknown> = { question: clean, top_k: topK }
  if (retrievalMode) body.retrieval_mode = retrievalMode
  if (history.length > 0) body.history = history

  const request = fetch(`${API_BASE}/query`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
    .then(async (response) => {
      if (!response.ok) throw new Error(await parseError(response))
      return (await response.json()) as RagAnswer
    })
    .finally(() => queryInFlight.delete(key))

  queryInFlight.set(key, request)
  return request
}

export async function streamKnowledge(
  question: string,
  options: {
    topK?: number
    retrievalMode?: RetrievalMode
    history?: ChatTurn[]
    onMetadata?: (meta: RagStreamMetadata) => void
    onToken?: (delta: string) => void
  },
): Promise<RagAnswer> {
  const body: Record<string, unknown> = {
    question: question.trim(),
    top_k: options.topK ?? 4,
  }
  if (options.retrievalMode) body.retrieval_mode = options.retrievalMode
  if (options.history && options.history.length > 0) body.history = options.history

  const response = await fetch(`${API_BASE}/query/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!response.ok) throw new Error(await parseError(response))
  if (!response.body) {
    return askKnowledge(question, options)
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let finalAnswer: RagAnswer | null = null

  const dispatchBlock = (block: string) => {
    let eventName = 'message'
    const dataLines: string[] = []
    for (const rawLine of block.split(/\r?\n/)) {
      if (rawLine.startsWith('event:')) {
        eventName = rawLine.slice(6).trim()
      } else if (rawLine.startsWith('data:')) {
        dataLines.push(rawLine.slice(5).trim())
      }
    }
    if (!dataLines.length) return
    const payload = JSON.parse(dataLines.join('\n')) as Record<string, unknown>
    if (eventName === 'metadata' && options.onMetadata) {
      options.onMetadata(payload as unknown as RagStreamMetadata)
    } else if (eventName === 'token' && options.onToken && typeof payload.delta === 'string') {
      options.onToken(payload.delta)
    } else if (eventName === 'done') {
      finalAnswer = payload as unknown as RagAnswer
    }
  }

  while (true) {
    const { done, value } = await reader.read()
    buffer += decoder.decode(value ?? new Uint8Array(), { stream: !done })
    const parts = buffer.split(/\r?\n\r?\n/)
    buffer = parts.pop() ?? ''
    for (const part of parts) {
      if (part.trim()) dispatchBlock(part)
    }
    if (done) break
  }
  if (buffer.trim()) dispatchBlock(buffer)
  if (!finalAnswer) throw new Error('Stream ended without a final response')
  return finalAnswer
}

export async function compareSimilarity(textA: string, textB: string): Promise<RagSimilarityResult> {
  const response = await fetch(`${API_BASE}/similarity`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text_a: textA, text_b: textB }),
  })
  if (!response.ok) throw new Error(await parseError(response))
  return (await response.json()) as RagSimilarityResult
}

export async function retrieveKnowledge(
  question: string,
  options?: { topK?: number; retrievalMode?: RetrievalMode; history?: ChatTurn[] },
): Promise<RagRetrieveResult> {
  const body: Record<string, unknown> = {
    question: question.trim(),
    top_k: options?.topK ?? 4,
  }
  if (options?.retrievalMode) body.retrieval_mode = options.retrievalMode
  if (options?.history && options.history.length > 0) body.history = options.history

  const response = await fetch(`${API_BASE}/retrieve`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!response.ok) throw new Error(await parseError(response))
  return (await response.json()) as RagRetrieveResult
}

/** Health is polled; cache it briefly and share one in-flight request. */
export function getHealth(force = false): Promise<RagHealth> {
  if (!force && healthCache && Date.now() - healthCache.at < HEALTH_TTL_MS) {
    return Promise.resolve(healthCache.value)
  }
  if (healthInFlight) return healthInFlight

  healthInFlight = fetch(`${API_BASE}/health`)
    .then(async (response) => {
      if (!response.ok) throw new Error(await parseError(response))
      const value = (await response.json()) as RagHealth
      healthCache = { at: Date.now(), value }
      return value
    })
    .finally(() => {
      healthInFlight = null
    })

  return healthInFlight
}

export async function getSources(limit = 50, offset = 0): Promise<RagSourcesPage> {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) })
  const response = await fetch(`${API_BASE}/sources?${params}`)
  if (!response.ok) throw new Error(await parseError(response))
  return (await response.json()) as RagSourcesPage
}

export async function getChunks(
  source?: string | null,
  limit = 25,
  offset = 0,
): Promise<RagChunksPage> {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) })
  if (source) params.set('source', source)
  const response = await fetch(`${API_BASE}/chunks?${params}`)
  if (!response.ok) throw new Error(await parseError(response))
  return (await response.json()) as RagChunksPage
}

export async function triggerIngest(
  reset = true,
  chunkingStrategy?: ChunkingStrategy,
): Promise<RagIngestReport> {
  const body: Record<string, unknown> = { reset }
  if (chunkingStrategy) body.chunking_strategy = chunkingStrategy
  const response = await fetch(`${API_BASE}/ingest`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!response.ok) throw new Error(await parseError(response))
  healthCache = null
  return (await response.json()) as RagIngestReport
}

export async function uploadDocument(file: File): Promise<RagUploadResponse> {
  const form = new FormData()
  form.append('file', file)
  const response = await fetch(`${API_BASE}/documents/upload`, {
    method: 'POST',
    body: form,
  })
  if (!response.ok) throw new Error(await parseError(response))
  healthCache = null
  return (await response.json()) as RagUploadResponse
}

export async function deleteDocument(filename: string): Promise<{ deleted: string; chunks_removed: number }> {
  const response = await fetch(`${API_BASE}/documents/${encodeURIComponent(filename)}`, {
    method: 'DELETE',
  })
  if (!response.ok) throw new Error(await parseError(response))
  healthCache = null
  return (await response.json()) as { deleted: string; chunks_removed: number }
}

export function stripCitations(answer: string): string {
  return answer
    .replace(/\s*\[\d+(?:\s*,\s*\d+)*\]/g, '')
    .replace(/\*\*(.*?)\*\*/g, '$1')
    .replace(/\s{2,}/g, ' ')
    .trim()
}
