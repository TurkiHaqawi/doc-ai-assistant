import {
  ArrowRight,
  ArrowUpRight,
  Cloud,
  FileText,
  Laptop,
  Lock,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import { type FormEvent, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router'
import { Button, Callout, Dot, EmptyState, Panel, Pill, Segmented, Select, SectionTitle, type Tone } from '../components/ui'
import {
  type AbstainReason,
  type Answer,
  type AnswerSource,
  type AskResponse,
  api,
  type DocumentMeta,
  type Provider,
  type SearchHit,
  type Segment,
} from '../lib/api'
import { cx, ms } from '../lib/cx'
import { modelName, pagesLabel } from '../lib/format'
import { useModels } from '../lib/useModels'

// ------------------------------------------------------------------ status
const REASON: Record<AbstainReason, { title: string; tone: Tone }> = {
  no_results: { title: 'Nothing matched', tone: 'neutral' },
  low_relevance: { title: 'Not found in your documents', tone: 'neutral' },
  not_in_sources: { title: 'Not found in your documents', tone: 'neutral' },
  local_only: { title: 'Answer is in a local-only document', tone: 'info' },
  no_provider: { title: 'No answer model available', tone: 'bad' },
  uncited: { title: 'Withheld: no source cited', tone: 'warn' },
  unsupported_numbers: { title: 'Withheld: numbers not in the sources', tone: 'warn' },
  refusal: { title: 'The model declined', tone: 'neutral' },
  llm_error: { title: 'The model could not answer', tone: 'bad' },
}

function StatusLine({ a }: { a: Answer }) {
  if (a.status === 'answered') return <Pill tone="ok">Answered</Pill>
  if (a.status === 'partial') return <Pill tone="warn">Answered, may be incomplete</Pill>
  const r = a.reason ? REASON[a.reason] : { title: 'No answer', tone: 'neutral' as Tone }
  return <Pill tone={r.tone}>{r.title}</Pill>
}

function WhoAnswered({ a }: { a: Answer }) {
  if (!a.provider) return null
  const sent = a.sources.reduce((n, s) => n + s.text.length, 0)
  return a.sent_to_cloud ? (
    <span className="inline-flex items-center gap-1.5 text-[13px] text-ink-2" title="These passages left this machine">
      <Cloud className="size-4" />
      {modelName(a.model)} · {a.sources.length} passage{a.sources.length === 1 ? '' : 's'} sent ({sent.toLocaleString()}{' '}
      characters)
    </span>
  ) : (
    <span className="inline-flex items-center gap-1.5 text-[13px] text-ink-2" title="Nothing left this machine">
      <Laptop className="size-4" />
      On this machine · {a.model ?? 'local model'}
    </span>
  )
}

// ------------------------------------------------------------------ answer
function AnswerText({ segments, onCite }: { segments: Segment[]; onCite: (n: number | null, scroll?: boolean) => void }) {
  return (
    <p dir="auto" className="text-[17px] leading-[1.7] whitespace-pre-line text-ink">
      {segments.map((s, i) => {
        const ns = [...new Set(s.citations.map((c) => c.source))]
        return (
          <span key={i}>
            {s.text}
            {ns.map((n) => (
              <button
                key={n}
                type="button"
                onMouseEnter={() => onCite(n)}
                onMouseLeave={() => onCite(null)}
                onFocus={() => onCite(n)}
                onBlur={() => onCite(null)}
                onClick={() => onCite(n, true)}
                title={s.citations.find((c) => c.source === n)?.cited_text}
                className="mx-0.5 inline-grid h-[18px] min-w-[18px] -translate-y-[3px] place-items-center rounded-[5px] bg-brand px-1 align-middle text-[11px] leading-none font-semibold text-on-brand tabular-nums hover:bg-brand-hover"
              >
                {n}
              </button>
            ))}
          </span>
        )
      })}
    </p>
  )
}

function AnswerPanel({ res, onCite }: { res: AskResponse; onCite: (n: number | null, scroll?: boolean) => void }) {
  const a = res.answer
  const t = res.retrieval
  const loadMs = (t.model_load_ms ?? 0) + (t.reranker_load_ms ?? 0)
  const retrievalMs = t.embed_ms + t.search_ms + (t.rerank_ms ?? 0)
  return (
    <Panel className="p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <StatusLine a={a} />
        <WhoAnswered a={a} />
      </div>

      {a.segments.length > 0 && (
        <div className="mt-5">
          <AnswerText segments={a.segments} onCite={onCite} />
        </div>
      )}
      {a.message && (
        <p dir="auto" className={cx('mt-4 text-[15px]', a.segments.length ? 'text-warn' : 'text-ink-2')}>
          {a.message}
        </p>
      )}

      {a.rejected_draft && (
        <details className="mt-5 rounded-lg border border-line bg-subtle px-4 py-3 text-sm">
          <summary className="cursor-pointer font-medium text-ink-2 marker:text-ink-3">The draft that was withheld</summary>
          <p className="mt-2 text-ink" dir="auto">
            {a.rejected_draft.map((s) => s.text).join('')}
          </p>
          {a.unsupported_numbers.length > 0 && (
            <p className="mt-2 text-bad">
              Not found in any cited passage: <span className="font-semibold">{a.unsupported_numbers.join(', ')}</span>
            </p>
          )}
        </details>
      )}

      <div className="mt-6 flex flex-wrap gap-x-4 gap-y-1 border-t border-line pt-4 text-[13px] text-ink-3 tabular-nums">
        {loadMs > 0 && <span>models loaded {ms(loadMs)}</span>}
        <span>search {ms(retrievalMs)}</span>
        {a.timings.generate_ms != null && <span>answer {ms(a.timings.generate_ms)}</span>}
        {a.usage && (
          <span>
            {a.usage.input_tokens.toLocaleString()} → {a.usage.output_tokens.toLocaleString()} tokens
          </span>
        )}
        {a.sent_to_cloud && (
          <Link to="/privacy" className="ml-auto inline-flex items-center gap-1 text-brand-ink hover:underline">
            What was sent <ArrowUpRight className="size-3.5" />
          </Link>
        )}
      </div>
    </Panel>
  )
}

// ------------------------------------------------------------------ evidence
function SourceCard({ src, cited, active }: { src: AnswerSource | SearchHit; cited: string[]; active?: boolean }) {
  const n = 'n' in src ? src.n : null
  const lines = src.text.split('\n').filter((l) => l.trim())
  const where = [src.filename, pagesLabel(src.pages)].filter(Boolean).join(' · ')
  return (
    <li
      id={n ? `source-${n}` : undefined}
      className={cx(
        'scroll-mt-6 rounded-xl border bg-surface p-4 transition-[border-color,box-shadow]',
        active ? 'border-brand-ink shadow-[0_0_0_3px] shadow-brand-ink/15' : 'border-line',
      )}
    >
      <div className="flex items-start gap-3">
        {n && (
          <span className="grid size-6 shrink-0 place-items-center rounded-md bg-brand text-[12px] font-semibold text-on-brand tabular-nums">
            {n}
          </span>
        )}
        <div className="min-w-0 flex-1">
          <Link
            to={`/documents/${src.doc_id}?chunk=${src.chunk_id}`}
            className="block truncate text-sm font-medium text-ink hover:text-brand-ink hover:underline"
            dir="auto"
            title="Open in the document inspector"
          >
            {where}
          </Link>
          {src.section_path.length > 0 && (
            <p className="truncate text-[13px] text-ink-3" dir="auto">
              {src.section_path.join(' › ')}
            </p>
          )}
        </div>
        {src.rerank_score != null && (
          <span
            className="shrink-0 font-mono text-[12px] text-ink-3 tabular-nums"
            title="Reranker relevance score: higher means more relevant"
          >
            {src.rerank_score.toFixed(1)}
          </span>
        )}
      </div>
      <div className="mt-3 space-y-0.5 text-sm" dir="auto">
        {lines.map((line, i) => {
          const isCited = cited.some((c) => c.includes(line.trim()))
          return (
            <p key={i} className={cx('rounded px-1.5 py-0.5', isCited ? 'bg-hl text-hl-ink' : 'text-ink-2')}>
              {line}
            </p>
          )
        })}
      </div>
    </li>
  )
}

function Evidence({ res, active }: { res: AskResponse; active: number | null }) {
  const a = res.answer
  const citedBySource = useMemo(() => {
    const m = new Map<number, string[]>()
    for (const s of a.segments) for (const c of s.citations) m.set(c.source, [...(m.get(c.source) ?? []), c.cited_text])
    return m
  }, [a])

  return (
    <div className="space-y-6">
      {a.sources.length > 0 && (
        <section>
          <SectionTitle aside={a.sent_to_cloud ? 'sent to the cloud model' : 'read on this machine'}>Sources</SectionTitle>
          <ol className="space-y-3">
            {a.sources.map((s) => (
              <SourceCard key={s.chunk_id} src={s} cited={citedBySource.get(s.n) ?? []} active={active === s.n} />
            ))}
          </ol>
        </section>
      )}

      {a.withheld.length > 0 && (
        <section className="rounded-xl border border-line bg-subtle p-4">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-ink">
            <Lock className="size-4" /> Not sent: local-only documents
          </h3>
          <ul className="mt-2 space-y-1 text-[13px] text-ink-2">
            {a.withheld.map((w) => (
              <li key={w.doc_id} dir="auto">
                {w.filename}: {w.chunks} matching passage{w.chunks > 1 ? 's' : ''}
                {w.relevant && <span className="font-medium text-warn"> · scored close to the answer</span>}
              </li>
            ))}
          </ul>
        </section>
      )}

      {a.sources.length === 0 && res.passages.length > 0 && (
        <section>
          <SectionTitle aside="shown here only, not sent">Closest passages</SectionTitle>
          <ol className="space-y-3">
            {res.passages.slice(0, 3).map((h) => (
              <SourceCard key={h.chunk_id} src={h} cited={[]} />
            ))}
          </ol>
        </section>
      )}
    </div>
  )
}

// ------------------------------------------------------------------ controls
function ModeHint({ provider, models }: { provider: Provider; models: ReturnType<typeof useModels> }) {
  const cloud = models?.cloud.available ? modelName(models.cloud.model) : null
  const local = models?.local.available ? models.local.model : null
  const text =
    provider === 'auto'
      ? `${cloud ?? 'The cloud model'} answers from cloud-allowed documents; ${local ?? 'the local model'} answers the rest on this machine.`
      : provider === 'cloud'
        ? `Only ${cloud ?? 'the cloud model'}. Questions about local-only documents are not answered.`
        : `Only ${local ?? 'the local model'}. Nothing leaves this machine; answers are less reliable.`
  return <p className="text-[13px] text-ink-3">{text}</p>
}

function LoadingState() {
  // Mounted fresh for every question (keyed by the request), so it starts at 0.
  const [started] = useState(() => Date.now())
  const [now, setNow] = useState(started)
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 100)
    return () => clearInterval(id)
  }, [])
  return (
    <Panel className="p-6">
      <div className="flex items-center gap-3 text-sm text-ink-2">
        <Sparkles className="size-4 animate-pulse text-brand-ink" />
        Searching your documents and writing a cited answer…
        <span className="ml-auto font-mono text-[13px] text-ink-3 tabular-nums">
          {((now - started) / 1000).toFixed(1)} s
        </span>
      </div>
      <div className="mt-5 space-y-2.5" aria-hidden>
        {[92, 78, 55].map((w) => (
          <div key={w} className="h-3.5 animate-pulse rounded bg-subtle" style={{ width: `${w}%` }} />
        ))}
      </div>
    </Panel>
  )
}

function Library({ docs, onPick }: { docs: DocumentMeta[]; onPick: (id: string) => void }) {
  if (docs.length === 0)
    return (
      <EmptyState
        icon={FileText}
        title="No searchable documents yet"
        action={
          <Link to="/documents">
            <Button variant="primary" icon={ArrowRight}>
              Upload documents
            </Button>
          </Link>
        }
      >
        Upload a PDF, Word file, slide deck or image. Once it is indexed you can ask questions about it here.
      </EmptyState>
    )
  return (
    <section>
      <SectionTitle aside={`${docs.length} indexed`}>Ask about one document</SectionTitle>
      <ul className="grid gap-2 sm:grid-cols-2">
        {docs.map((d) => (
          <li key={d.doc_id}>
            <button
              type="button"
              onClick={() => onPick(d.doc_id)}
              className="flex w-full items-center gap-3 rounded-xl border border-line bg-surface px-4 py-3 text-left transition-colors hover:border-line-strong hover:bg-subtle"
            >
              <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-subtle text-ink-2">
                <FileText className="size-[18px]" />
              </span>
              <span className="min-w-0 flex-1">
                <span className="block truncate text-sm font-medium text-ink" dir="auto">
                  {d.filename}
                </span>
                <span className="text-[13px] text-ink-3">
                  {d.num_pages ? `${d.num_pages} page${d.num_pages > 1 ? 's' : ''} · ` : ''}
                  {d.num_chunks} passages
                </span>
              </span>
              <span
                className="inline-flex shrink-0 items-center gap-1 text-[13px] text-ink-3"
                title={d.allow_cloud ? 'May be sent to the cloud model' : 'Never leaves this machine'}
              >
                {d.allow_cloud ? <Cloud className="size-4" /> : <Lock className="size-4" />}
                {d.allow_cloud ? 'Cloud' : 'Local'}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}

// ------------------------------------------------------------------ page
export default function AskPage() {
  const [params, setParams] = useSearchParams()
  const q = params.get('q') ?? ''
  const provider = (params.get('p') ?? 'auto') as Provider
  const scope = params.get('doc') ?? ''
  const models = useModels()
  const [draft, setDraft] = useState(q)
  const [draftFor, setDraftFor] = useState(q)
  const [docs, setDocs] = useState<DocumentMeta[]>([])
  // The latest result, tagged with the request it answers: a result for an older
  // question is never shown, and "loading" is simply "no result for this key yet".
  const [result, setResult] = useState<{ key: string; res?: AskResponse; error?: string } | null>(null)
  const [active, setActive] = useState<number | null>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const key = JSON.stringify([q, provider, scope])

  // Back/forward navigation changes the question in the URL: show it in the box.
  if (draftFor !== q) {
    setDraftFor(q)
    setDraft(q)
  }

  useEffect(() => {
    api.list().then((d) => setDocs(d.filter((m) => m.status === 'indexed')), () => {})
  }, [])

  useEffect(() => {
    if (!q) return
    const ctrl = new AbortController()
    api.ask({ question: q, provider, doc_ids: scope ? [scope] : undefined }, ctrl.signal).then(
      (r) => setResult({ key, res: r }),
      (e) => {
        if (!ctrl.signal.aborted) setResult({ key, error: (e as Error).message })
      },
    )
    return () => ctrl.abort()
  }, [key, q, provider, scope])

  const current = result?.key === key ? result : null
  const res = current?.res ?? null
  const error = current?.error ?? null
  const loading = q !== '' && current === null

  function update(next: Record<string, string>) {
    const p = new URLSearchParams(params)
    for (const [k, v] of Object.entries(next)) {
      if (v && !(k === 'p' && v === 'auto')) p.set(k, v)
      else p.delete(k)
    }
    setParams(p)
  }

  function submit(e?: FormEvent) {
    e?.preventDefault()
    if (draft.trim()) update({ q: draft.trim() })
  }

  function cite(n: number | null, scroll?: boolean) {
    setActive(n)
    if (n && scroll) document.getElementById(`source-${n}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }

  const scopeDoc = docs.find((d) => d.doc_id === scope)
  const cloudCount = docs.filter((d) => d.allow_cloud).length

  return (
    <div className="space-y-8">
      {/* ---- question ---- */}
      <section>
        <h1 className="font-display text-[34px] leading-[1.08] font-bold tracking-[-0.025em] text-ink sm:text-[44px]">
          Ask your documents
        </h1>
        <p className="mt-2 max-w-2xl text-[16px] text-ink-2">
          Answers come only from your files, with the source of every claim. When the files don't say, you get "not
          found" instead of a guess.
        </p>

        <form onSubmit={submit} className="mt-6">
          <div className="flex items-end gap-2 rounded-2xl border border-line-strong bg-surface p-2 shadow-sm focus-within:border-brand-ink focus-within:shadow-[0_0_0_4px] focus-within:shadow-brand-ink/10">
            <textarea
              ref={inputRef}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault()
                  submit()
                }
              }}
              rows={1}
              dir="auto"
              maxLength={1000}
              placeholder="e.g. When is the payment due?  ·  متى آخر موعد للدفع؟"
              aria-label="Your question"
              className="field-sizing-content max-h-48 min-h-11 flex-1 resize-none bg-transparent px-3 py-2.5 text-[16px] text-ink outline-none placeholder:text-ink-3"
            />
            <Button
              type="submit"
              variant="primary"
              size="lg"
              icon={ArrowRight}
              loading={loading}
              className="rounded-xl"
            >
              Ask
            </Button>
          </div>
        </form>

        <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-3">
          <Select
            value={scope}
            onChange={(e) => update({ doc: e.target.value })}
            aria-label="Which documents to search"
            className="max-w-72"
          >
            <option value="">All documents ({docs.length})</option>
            {docs.map((d) => (
              <option key={d.doc_id} value={d.doc_id}>
                {d.filename}
              </option>
            ))}
          </Select>
          <Segmented<Provider>
            value={provider}
            onChange={(v) => update({ p: v })}
            options={[
              { value: 'auto', label: 'Auto' },
              {
                value: 'cloud',
                label: (
                  <>
                    <Dot on={models ? models.cloud.available : null} /> Cloud
                  </>
                ),
              },
              {
                value: 'local',
                label: (
                  <>
                    <Dot on={models ? models.local.available : null} /> Local
                  </>
                ),
              },
            ]}
          />
          <Link to="/privacy" className="inline-flex items-center gap-1.5 text-[13px] text-ink-2 hover:text-ink">
            <ShieldCheck className="size-4" />
            {cloudCount} of {docs.length} documents may use the cloud
          </Link>
        </div>
        <div className="mt-2">
          <ModeHint provider={provider} models={models} />
        </div>
      </section>

      {/* ---- result ---- */}
      {error && <Callout tone="bad">{error}</Callout>}

      {loading && <LoadingState key={key} />}

      {res && (
        <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
          <div className="space-y-3 xl:sticky xl:top-6">
            {scopeDoc && (
              <p className="text-[13px] text-ink-3" dir="auto">
                Searched only <span className="font-medium text-ink-2">{scopeDoc.filename}</span>
              </p>
            )}
            <AnswerPanel res={res} onCite={cite} />
          </div>
          <Evidence res={res} active={active} />
        </div>
      )}

      {!q && (
        <Library
          docs={docs}
          onPick={(id) => {
            update({ doc: id })
            inputRef.current?.focus()
          }}
        />
      )}


    </div>
  )
}
