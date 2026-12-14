import { ArrowDown, ArrowUp, Equal, Search as SearchIcon } from 'lucide-react'
import { type FormEvent, useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router'
import { Button, Callout, EmptyState, PageHeader, Segmented, Select, Spinner, Switch } from '../components/ui'
import { api, type DocumentMeta, type SearchHit, type SearchMode, type SearchResponse } from '../lib/api'
import { cx, ms } from '../lib/cx'
import { pagesLabel } from '../lib/format'
import { chunkTypeStyle } from '../lib/labels'

type View = SearchMode | 'compare'

const VIEWS: { value: View; label: string; title: string }[] = [
  { value: 'hybrid', label: 'Hybrid', title: 'Meaning + keyword candidates, merged by rank (RRF)' },
  { value: 'dense', label: 'Meaning', title: 'Embeddings only (e5): matches meaning, across languages' },
  { value: 'sparse', label: 'Keywords', title: 'BM25 only: exact words, numbers, names' },
  { value: 'compare', label: 'Compare all', title: 'Every stage side by side: hover a result to find it in the other lists' },
]
/** One search request = one column of results. */
type Column = { key: string; mode: SearchMode; rerank: boolean; title: string; help: string }
const COMPARE: Column[] = [
  { key: 'dense', mode: 'dense', rerank: false, title: 'Meaning', help: 'embeddings' },
  { key: 'sparse', mode: 'sparse', rerank: false, title: 'Keywords', help: 'BM25' },
  { key: 'hybrid', mode: 'hybrid', rerank: false, title: 'Hybrid', help: 'merged by RRF' },
  { key: 'hybrid+rr', mode: 'hybrid', rerank: true, title: 'Hybrid + reranker', help: 'cross-encoder' },
]
const LIMIT = 10

function RankChip({ label, rank }: { label: string; rank: number | null }) {
  return (
    <span
      className={cx('rounded-md bg-subtle px-1.5 py-0.5 font-mono text-[12px] tabular-nums', rank === null ? 'text-ink-3' : 'text-ink-2')}
      title={rank === null ? `not among the ${label} candidates` : `${label} rank before merging`}
    >
      {label} {rank === null ? '–' : `#${rank}`}
    </span>
  )
}

/** How far the reranker moved this passage from its first-stage rank. */
function MoveChip({ from, to }: { from: number; to: number }) {
  const d = from - to
  const Icon = d > 0 ? ArrowUp : d < 0 ? ArrowDown : Equal
  return (
    <span
      className={cx(
        'inline-flex items-center gap-0.5 rounded-md px-1.5 py-0.5 font-mono text-[12px] tabular-nums',
        d > 0 ? 'bg-ok-bg text-ok' : 'bg-subtle text-ink-3',
      )}
      title={`first-stage rank #${from} → after reranking #${to}`}
    >
      <Icon className="size-3" />
      {d !== 0 && Math.abs(d)} from #{from}
    </span>
  )
}

function HitCard({
  hit,
  compact,
  highlighted,
  onHover,
}: {
  hit: SearchHit
  compact?: boolean
  highlighted?: boolean
  onHover?: (id: string | null) => void
}) {
  const style = chunkTypeStyle(hit.type)
  return (
    <li
      onMouseEnter={() => onHover?.(hit.chunk_id)}
      onMouseLeave={() => onHover?.(null)}
      className={cx(
        'rounded-xl border bg-surface p-4 transition-[border-color,box-shadow]',
        highlighted ? 'border-brand-ink shadow-[0_0_0_3px] shadow-brand-ink/15' : 'border-line',
      )}
    >
      <div className="flex flex-wrap items-center gap-2 text-[13px]">
        <span className="font-display text-base font-semibold text-ink tabular-nums">{hit.rank}</span>
        <span className="inline-flex items-center gap-1.5 text-ink-2">
          <span className="size-2 rounded-sm" style={{ background: style.color }} aria-hidden />
          {hit.type}
        </span>
        {hit.stage1_rank !== null && <MoveChip from={hit.stage1_rank} to={hit.rank} />}
        {!compact && (
          <>
            <RankChip label="meaning" rank={hit.dense_rank} />
            <RankChip label="keywords" rank={hit.sparse_rank} />
          </>
        )}
        <span
          className="ml-auto font-mono text-[12px] text-ink-3 tabular-nums"
          title={
            hit.rerank_score !== null
              ? 'Reranker score: higher = more relevant; comparable across questions'
              : 'First-stage score: not comparable across modes'
          }
        >
          {hit.rerank_score !== null ? hit.rerank_score.toFixed(2) : hit.score.toFixed(hit.score < 1 ? 4 : 2)}
        </span>
      </div>
      <Link
        to={`/documents/${hit.doc_id}?chunk=${hit.chunk_id}`}
        className="mt-2 block truncate text-sm font-medium text-ink hover:text-brand-ink hover:underline"
        dir="auto"
      >
        {[hit.filename, pagesLabel(hit.pages), `#${hit.seq}`].filter(Boolean).join(' · ')}
      </Link>
      {hit.section_path.length > 0 && (
        <p className="truncate text-[13px] text-ink-3" dir="auto">
          {hit.section_path.join(' › ')}
        </p>
      )}
      <p dir="auto" className={cx('mt-2 text-sm whitespace-pre-line text-ink-2', compact ? 'line-clamp-3' : 'line-clamp-5')}>
        {hit.text}
      </p>
    </li>
  )
}

export default function SearchPage() {
  // Query state lives in the URL: shareable, and the back button works.
  const [params, setParams] = useSearchParams()
  const q = params.get('q') ?? ''
  const view = (params.get('mode') as View | null) ?? 'hybrid'
  const docFilter = params.get('doc') ?? ''
  const rerankOn = params.get('rr') !== '0'

  const [draft, setDraft] = useState(q)
  const [docs, setDocs] = useState<DocumentMeta[]>([])
  // Results are tagged with the request they answer; "loading" = none for this key yet.
  const [result, setResult] = useState<{ key: string; byColumn?: Record<string, SearchResponse>; error?: string } | null>(
    null,
  )
  const [hovered, setHovered] = useState<string | null>(null)

  useEffect(() => {
    api.list().then((d) => setDocs(d.filter((m) => m.status === 'indexed')), () => {})
  }, [])

  const key = JSON.stringify([q, view, docFilter, rerankOn])
  useEffect(() => {
    if (!q) return
    const columns: Column[] =
      view === 'compare' ? COMPARE : [{ key: view, mode: view, rerank: rerankOn, title: view, help: '' }]
    const ctrl = new AbortController()
    Promise.all(
      columns.map((c) =>
        api.search(
          { query: q, mode: c.mode, rerank: c.rerank, limit: LIMIT, doc_ids: docFilter ? [docFilter] : undefined },
          ctrl.signal,
        ),
      ),
    ).then(
      (rs) => setResult({ key, byColumn: Object.fromEntries(rs.map((r, i) => [columns[i].key, r])) }),
      (e) => {
        if (!ctrl.signal.aborted) setResult({ key, error: (e as Error).message })
      },
    )
    return () => ctrl.abort()
  }, [key, q, view, docFilter, rerankOn])

  const current = result?.key === key ? result : null
  const results = current?.byColumn ?? {}
  const error = current?.error ?? null
  const loading = q !== '' && current === null

  function update(next: { q?: string; mode?: View; doc?: string; rr?: string }) {
    const p = new URLSearchParams(params)
    for (const [k, v] of Object.entries(next)) {
      if (v) p.set(k, v)
      else p.delete(k)
    }
    setParams(p)
  }

  function submit(e: FormEvent) {
    e.preventDefault()
    if (draft.trim()) update({ q: draft.trim() })
  }

  const all = Object.values(results)
  const first = all[0]
  const reranked = all.find((r) => r.reranked)
  const loadMs = all.reduce((t, r) => t + (r.timings.model_load_ms ?? 0) + (r.timings.reranker_load_ms ?? 0), 0)

  return (
    <div className="space-y-6">
      <PageHeader
        title="Retrieval lab"
        description="See how each search stage ranks your passages, before any answer is written. Stage one merges meaning and keyword search; stage two rereads the top 20 with a reranker."
      />

      <form onSubmit={submit} className="flex flex-wrap gap-2">
        <div className="flex min-w-72 flex-1 items-center gap-2 rounded-lg border border-line-strong bg-surface px-3 focus-within:border-brand-ink">
          <SearchIcon className="size-4 shrink-0 text-ink-3" />
          <input
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            dir="auto"
            placeholder="Search in Arabic or English"
            aria-label="Search query"
            className="h-10 flex-1 bg-transparent text-[15px] text-ink outline-none placeholder:text-ink-3"
          />
        </div>
        <Select
          value={docFilter}
          onChange={(e) => update({ doc: e.target.value })}
          className="h-10 max-w-64"
          aria-label="Restrict to one document"
        >
          <option value="">All documents</option>
          {docs.map((d) => (
            <option key={d.doc_id} value={d.doc_id}>
              {d.filename}
            </option>
          ))}
        </Select>
        <Button type="submit" variant="primary" className="h-10">
          Search
        </Button>
      </form>

      <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
        <Segmented<View> value={view} options={VIEWS} onChange={(v) => update({ mode: v })} />
        <Switch
          checked={view === 'compare' || rerankOn}
          disabled={view === 'compare'}
          onChange={(on) => update({ rr: on ? undefined : '0' })}
          label={<span className="text-ink-2">Reranker</span>}
          title={view === 'compare' ? 'Compare always shows both' : 'Stage two: reorder the top candidates with a cross-encoder'}
        />
        {loading && <Spinner />}
        {first && !loading && (
          <p className="text-[13px] text-ink-3 tabular-nums">
            {loadMs ? `models loaded ${ms(loadMs)} · ` : ''}
            embed {ms(first.timings.embed_ms)} · search {ms(first.timings.search_ms)}
            {reranked?.timings.rerank_ms != null && ` · rerank ${reranked.candidates} in ${ms(reranked.timings.rerank_ms)}`}
            {' · '}
            <span className={first.query_terms === 0 ? 'font-medium text-warn' : ''}>
              {first.query_terms === 0
                ? 'no keywords left after stop-words: keyword search cannot see this query'
                : `${first.query_terms} keyword${first.query_terms > 1 ? 's' : ''}`}
            </span>
          </p>
        )}
      </div>

      {error && <Callout tone="bad">{error}</Callout>}

      {!q && (
        <EmptyState icon={SearchIcon} title="Search every indexed document">
          Try the same question in different words, or switch to Compare all to watch each stage find (or miss) the
          right passage.
        </EmptyState>
      )}

      {q && !loading && view !== 'compare' && results[view] &&
        (results[view].hits.length === 0 ? (
          <EmptyState icon={SearchIcon} title="No results">
            Is anything indexed yet?
          </EmptyState>
        ) : (
          <ol className="space-y-3">
            {results[view].hits.map((h) => (
              <HitCard key={h.chunk_id} hit={h} />
            ))}
          </ol>
        ))}

      {q && !loading && view === 'compare' && (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          {COMPARE.map(({ key, title, help }) => (
            <section key={key} className="min-w-0">
              <h2 className="mb-3 flex items-baseline gap-2 font-display text-[15px] font-semibold text-ink">
                {title} <span className="text-[13px] font-normal text-ink-3">{help}</span>
              </h2>
              <ol className="space-y-2.5">
                {(results[key]?.hits ?? []).map((h) => (
                  <HitCard key={h.chunk_id} hit={h} compact highlighted={hovered === h.chunk_id} onHover={setHovered} />
                ))}
                {results[key]?.hits.length === 0 && <p className="text-[13px] text-ink-3">No results.</p>}
              </ol>
            </section>
          ))}
        </div>
      )}
    </div>
  )
}
