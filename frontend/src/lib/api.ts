// Typed client for the DocAI backend. Every backend call goes through here,
// so URL prefixes and error handling live in one place.
// Types mirror backend/src/docai/documents/models.py.

// ---------------------------------------------------------------- health
export type Health = {
  status: 'ok' | 'degraded'
  qdrant: 'up' | 'down'
  collections: string[]
  detail: string | null
}

export type HealthResult =
  | { kind: 'ok'; health: Health }
  | { kind: 'degraded'; health: Health } // API up, Qdrant down (HTTP 503)
  | { kind: 'api-down'; error: string } // API unreachable / unexpected response

export async function getHealth(signal?: AbortSignal): Promise<HealthResult> {
  let res: Response
  try {
    res = await fetch('/api/health', { signal })
  } catch (err) {
    return { kind: 'api-down', error: String(err) }
  }
  // 200 and 503 both carry a Health body; anything else (e.g. 502 from the
  // Vite proxy when the API container is stopped) means the API itself is down.
  if (res.status === 200 || res.status === 503) {
    const health = (await res.json()) as Health
    return { kind: res.status === 200 ? 'ok' : 'degraded', health }
  }
  return { kind: 'api-down', error: `HTTP ${res.status} ${res.statusText}` }
}

// ---------------------------------------------------------------- documents
export type OcrMode = 'auto' | 'force' | 'off'
export type DocStatus =
  | 'queued'
  | 'parsing'
  | 'parsed'
  | 'chunking'
  | 'chunked'
  | 'indexing'
  | 'indexed'
  | 'failed'

export type DocumentMeta = {
  doc_id: string
  sha256: string
  filename: string
  ext: string
  size_bytes: number
  ocr_mode: OcrMode
  status: DocStatus
  error: string | null
  attempts: number
  progress: { completed_pages: number; total_pages: number | null } | null
  created_at: string
  updated_at: string
  parse_started_at: string | null
  parse_seconds: number | null
  num_pages: number | null
  num_elements: number | null
  num_tables: number | null
  num_text_repairs: number | null
  num_chunks: number | null
  chunker: string | null
  num_points: number | null
  index_run: string | null
  index_seconds: number | null
  /** May this document's chunks be sent to the cloud LLM? Off by default. */
  allow_cloud: boolean
}

/** Fractions of the page (0..1), origin top-left. */
export type BBox = { l: number; t: number; r: number; b: number }

export type DocElement = {
  ref: string
  label: string
  layer: 'body' | 'furniture' | string
  depth: number
  heading_level: number | null
  text: string
  page: number | null
  bbox: BBox | null
  inside_picture: boolean
  table: string[][] | null
  caption: string | null
  /** Raw extraction before a text repair; null if untouched. */
  repaired_from: string | null
}

export type PageInfo = { page: number; width: number; height: number; has_image: boolean }
export type ParsedDocument = { doc_id: string; pages: PageInfo[]; elements: DocElement[] }

// ---------------------------------------------------------------- chunks
export type ChunkType = 'text' | 'table' | 'figure'
export type SourceRegion = { ref: string; page: number | null; bbox: BBox | null }
export type Chunk = {
  chunk_id: string
  seq: number
  type: ChunkType
  section_path: string[]
  text: string
  embed_text: string
  token_count: number
  pages: number[]
  regions: SourceRegion[]
  lang: 'ar' | 'en' | 'mixed' | 'other'
}
export type ChunkingConfig = { max_tokens: number; include_figures: boolean }
export type ChunkStats = {
  count: number
  by_type: Record<string, number>
  by_lang: Record<string, number>
  tokens_min: number
  tokens_avg: number
  tokens_max: number
  over_model_limit: number
}
export type ChunkSet = {
  doc_id: string
  chunker: string
  config: ChunkingConfig
  model: string
  model_max_tokens: number
  stats: ChunkStats
  chunks: Chunk[]
}

// ---------------------------------------------------------------- search
export type SearchMode = 'hybrid' | 'dense' | 'sparse'
export type SearchHit = {
  chunk_id: string
  doc_id: string
  filename: string
  seq: number
  type: ChunkType
  section_path: string[]
  text: string
  pages: number[]
  regions: SourceRegion[]
  lang: Chunk['lang']
  rank: number
  /** Stage-1 score: RRF (hybrid), cosine (dense) or BM25 (sparse); not comparable across modes. */
  score: number
  dense_rank: number | null
  sparse_rank: number | null
  /** Set only when reranked: rank before stage 2, and the cross-encoder logit. */
  stage1_rank: number | null
  rerank_score: number | null
}
export type SearchResponse = {
  query: string
  mode: SearchMode
  collection: string
  hits: SearchHit[]
  query_terms: number
  reranked: boolean
  /** Stage-1 hits retrieved (the reranker's input when reranked). */
  candidates: number
  reranker_model: string | null
  timings: {
    model_load_ms: number | null
    reranker_load_ms: number | null
    embed_ms: number
    search_ms: number
    rerank_ms: number | null
  }
}
export type SearchRequest = {
  query: string
  mode: SearchMode
  limit?: number
  doc_ids?: string[]
  rerank?: boolean
  candidates?: number
}

// ---------------------------------------------------------------- ask
export type AnswerStatus = 'answered' | 'partial' | 'abstained'
export type AbstainReason =
  | 'no_results'
  | 'low_relevance'
  | 'local_only'
  | 'no_provider'
  | 'not_in_sources'
  | 'uncited'
  | 'unsupported_numbers'
  | 'refusal'
  | 'llm_error'
export type AnswerSource = {
  n: number
  chunk_id: string
  doc_id: string
  filename: string
  seq: number
  type: ChunkType
  section_path: string[]
  text: string
  pages: number[]
  regions: SourceRegion[]
  lang: Chunk['lang']
  rerank_score: number | null
}
export type Citation = { source: number; chunk_id: string; cited_text: string }
export type Segment = { text: string; citations: Citation[] }
export type Withheld = {
  doc_id: string
  filename: string
  chunks: number
  best_rank: number
  best_score: number | null
  relevant: boolean
}
export type Answer = {
  question: string
  status: AnswerStatus
  reason: AbstainReason | null
  message: string | null
  segments: Segment[]
  /** Exactly what was sent to the LLM. */
  sources: AnswerSource[]
  withheld: Withheld[]
  rejected_draft: Segment[] | null
  unsupported_numbers: string[]
  model: string | null
  usage: { input_tokens: number; output_tokens: number } | null
  /** Who generated it: "anthropic" (cloud) or "ollama" (this machine). */
  provider: string | null
  sent_to_cloud: boolean
  timings: Record<string, number>
}
export type AskResponse = {
  answer: Answer
  passages: SearchHit[]
  llm_configured: boolean
  local_llm_available: boolean
  retrieval: SearchResponse['timings']
}
/** auto: cloud for cloud-allowed evidence, local for the rest. */
export type Provider = 'auto' | 'cloud' | 'local'
export type AuditEntry = {
  ts: string
  provider: string
  model: string
  question: string
  doc_ids: string[]
  chunk_ids: string[]
  chars_sent: number
  ok: boolean
  input_tokens: number | null
  output_tokens: number | null
}

/** How much of a document has ever been sent to a cloud model. */
export type Exposure = {
  doc_id: string
  requests: number
  sent_chunks: number
  total_chunks: number
  last_sent: string | null
}
export type ModelInfo = { available: boolean; model: string | null; cloud: boolean }
export type ModelsStatus = { cloud: ModelInfo; local: ModelInfo }

export class ApiError extends Error {
  readonly status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  return (await requestWithStatus<T>(path, init)).body
}

async function requestWithStatus<T>(path: string, init?: RequestInit): Promise<{ body: T; status: number }> {
  const res = await fetch(path, init)
  if (!res.ok) {
    let message = `HTTP ${res.status}`
    try {
      const body = await res.json()
      if (typeof body?.detail === 'string') message = body.detail
      else if (body?.detail) message = JSON.stringify(body.detail)
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, message)
  }
  if (res.status === 204) return { body: undefined as T, status: 204 }
  const type = res.headers.get('content-type') ?? ''
  const body = (await (type.includes('application/json') ? res.json() : res.text())) as T
  return { body, status: res.status }
}

const base = '/api/documents'

export const api = {
  list: () => request<DocumentMeta[]>(base),
  get: (id: string) => request<DocumentMeta>(`${base}/${id}`),
  /** 202 = new document queued; 200 = identical bytes already uploaded (duplicate). */
  upload: async (file: File, ocr: OcrMode) => {
    const form = new FormData()
    form.append('file', file)
    form.append('ocr', ocr)
    const { body, status } = await requestWithStatus<DocumentMeta>(base, { method: 'POST', body: form })
    return { meta: body, duplicate: status === 200 }
  },
  reparse: (id: string, ocr: OcrMode) =>
    request<DocumentMeta>(`${base}/${id}/reparse`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ocr }),
    }),
  remove: (id: string) => request<void>(`${base}/${id}`, { method: 'DELETE' }),
  elements: (id: string) => request<ParsedDocument>(`${base}/${id}/elements`),
  markdown: (id: string) => request<string>(`${base}/${id}/markdown`),
  chunks: (id: string) => request<ChunkSet>(`${base}/${id}/chunks`),
  baselineChunks: (id: string) => request<ChunkSet>(`${base}/${id}/chunks/baseline`),
  previewChunks: (id: string, cfg: ChunkingConfig, signal?: AbortSignal) =>
    request<ChunkSet>(`${base}/${id}/chunks/preview`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(cfg),
      signal,
    }),
  rechunk: (id: string) => request<DocumentMeta>(`${base}/${id}/rechunk`, { method: 'POST' }),
  reindex: (id: string) => request<DocumentMeta>(`${base}/${id}/reindex`, { method: 'POST' }),
  setCloud: (id: string, allowed: boolean) =>
    request<DocumentMeta>(`${base}/${id}/cloud`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ allowed }),
    }),
  ask: (body: { question: string; doc_ids?: string[]; provider?: Provider }, signal?: AbortSignal) =>
    request<AskResponse>('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    }),
  llmAudit: (n = 30) => request<AuditEntry[]>(`/api/audit/llm?n=${n}`),
  models: () => request<ModelsStatus>('/api/models'),
  exposure: () => request<Exposure[]>('/api/audit/exposure'),
  search: (body: SearchRequest, signal?: AbortSignal) =>
    request<SearchResponse>('/api/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    }),
  pageImageUrl: (id: string, page: number) => `${base}/${id}/pages/${page}.png`,
  fileUrl: (id: string) => `${base}/${id}/file`,
}

// Mirrors IN_PROGRESS / RUNNING / HAS_ELEMENTS / HAS_CHUNKS in documents/models.py.
const ACTIVE: DocStatus[] = ['queued', 'parsing', 'parsed', 'chunking', 'chunked', 'indexing']
const RUNNING: DocStatus[] = ['parsing', 'chunking', 'indexing']
const WITH_ELEMENTS: DocStatus[] = ['parsed', 'chunking', 'chunked', 'indexing', 'indexed']
const WITH_CHUNKS: DocStatus[] = ['chunked', 'indexing', 'indexed']

/** The worker still has work to do on this document (waiting or running). */
export const isActive = (s: DocStatus) => ACTIVE.includes(s)
/** A worker child process is working on it right now. */
export const isRunning = (s: DocStatus) => RUNNING.includes(s)
/** Parse output (elements, page images, markdown) exists. */
export const hasElements = (s: DocStatus) => WITH_ELEMENTS.includes(s)
/** chunks.json exists. */
export const hasChunks = (s: DocStatus) => WITH_CHUNKS.includes(s)
