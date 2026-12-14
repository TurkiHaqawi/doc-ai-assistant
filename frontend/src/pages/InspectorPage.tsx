import { ChevronLeft, ChevronRight, ExternalLink, RefreshCw, Wand2 } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router'
import { StatusBadge } from '../components/Badge'
import { ChunkCard, type ChunkMode, ChunkStatsTiles, CompareTable, PreviewControls } from '../components/ChunksPanel'
import { OcrSelect } from '../components/OcrSelect'
import { Button, Callout, Figures, Segmented, Spinner, Switch } from '../components/ui'
import { cx } from '../lib/cx'
import {
  api,
  type BBox,
  type ChunkingConfig,
  type ChunkSet,
  type DocElement,
  type DocumentMeta,
  hasChunks,
  hasElements,
  isActive,
  type OcrMode,
  type ParsedDocument,
} from '../lib/api'
import { formatSeconds } from '../lib/format'
import { chunkTypeStyle, labelStyle } from '../lib/labels'
import { usePolling } from '../lib/usePolling'

type Tab = 'elements' | 'chunks' | 'markdown'

// ------------------------------------------------------------------ page view
type Box = {
  key: string
  bbox: BBox
  color: string
  selected: boolean
  dashed?: boolean
  title: string
  onClick: () => void
}

function PageView({ docId, page, hasImage, boxes }: { docId: string; page: number; hasImage: boolean; boxes: Box[] }) {
  if (!hasImage) {
    return (
      <div className="flex h-64 items-center justify-center rounded-xl border border-dashed border-line-strong text-sm text-ink-3">
        No image for this page
      </div>
    )
  }
  const anySelected = boxes.some((b) => b.selected)
  return (
    <div className="relative overflow-hidden rounded-xl border border-line bg-white shadow-sm">
      <img src={api.pageImageUrl(docId, page)} alt={`Page ${page}`} className="block w-full select-none" />
      {boxes.map((b) => (
        <button
          key={b.key}
          type="button"
          title={b.title}
          onClick={b.onClick}
          className="absolute cursor-pointer rounded-[2px] transition-[opacity,background-color]"
          style={{
            left: `${b.bbox.l * 100}%`,
            top: `${b.bbox.t * 100}%`,
            width: `${(b.bbox.r - b.bbox.l) * 100}%`,
            height: `${(b.bbox.b - b.bbox.t) * 100}%`,
            border: `${b.selected ? 2.5 : 1.5}px ${b.dashed ? 'dashed' : 'solid'} ${b.color}`,
            background: b.selected ? `${b.color}40` : `${b.color}14`,
            opacity: anySelected && !b.selected ? 0.4 : 1,
            zIndex: b.selected ? 10 : 1,
          }}
        />
      ))}
    </div>
  )
}

// ------------------------------------------------------------------ element card
function TableGrid({ rows }: { rows: string[][] }) {
  return (
    <div className="mt-2 overflow-x-auto rounded-lg border border-line">
      <table className="min-w-full border-collapse text-[13px]" dir="auto">
        <tbody>
          {rows.map((row, r) => (
            <tr key={r} className={r === 0 ? 'bg-subtle font-medium' : ''}>
              {row.map((cell, c) => (
                <td key={c} className="border-b border-l border-line px-2 py-1 align-top first:border-l-0" dir="auto">
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function Tag({ children, title, className }: { children: React.ReactNode; title?: string; className?: string }) {
  return (
    <span title={title} className={cx('rounded-md bg-subtle px-1.5 py-0.5 text-[12px] text-ink-2', className)}>
      {children}
    </span>
  )
}

function ElementCard({ el, selected, onSelect }: { el: DocElement; selected: boolean; onSelect: () => void }) {
  const ref = useRef<HTMLDivElement>(null)
  const style = labelStyle(el.label)
  useEffect(() => {
    if (selected) ref.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [selected])

  return (
    <div
      ref={ref}
      onClick={onSelect}
      className={cx(
        'cursor-pointer rounded-xl border bg-surface p-3.5 transition-[border-color,box-shadow]',
        selected ? 'border-brand-ink shadow-[0_0_0_3px] shadow-brand-ink/15' : 'border-line hover:border-line-strong',
        el.layer === 'furniture' && 'opacity-60',
      )}
    >
      <div className="flex flex-wrap items-center gap-1.5 text-[13px]">
        <span className="inline-flex items-center gap-1.5 font-medium text-ink-2">
          <span className="size-2 rounded-sm" style={{ background: style.color }} aria-hidden />
          {style.name}
          {el.heading_level ? ` H${el.heading_level}` : ''}
        </span>
        {el.layer === 'furniture' && <Tag>header/footer · not searchable</Tag>}
        {el.inside_picture && <Tag>inside a picture</Tag>}
        {el.repaired_from && (
          <Tag title={`Split words re-joined. Raw extraction:\n${el.repaired_from}`} className="cursor-help">
            <Wand2 className="mr-1 inline size-3" />
            repaired
          </Tag>
        )}
        <span className="ml-auto font-mono text-[12px] text-ink-3">{el.ref}</span>
      </div>
      {el.text && (
        <p
          dir="auto"
          className={cx(
            'mt-1.5 text-sm whitespace-pre-wrap text-ink',
            (el.label === 'section_header' || el.label === 'title') && 'font-semibold',
          )}
        >
          {el.text}
        </p>
      )}
      {el.table && <TableGrid rows={el.table} />}
      {el.caption && (
        <p dir="auto" className="mt-1 text-[13px] text-ink-3 italic">
          {el.caption}
        </p>
      )}
      {!el.text && !el.table && !el.caption && <p className="mt-1 text-[13px] text-ink-3 italic">no text</p>}
    </div>
  )
}

// ------------------------------------------------------------------ page
export default function InspectorPage() {
  const { docId = '' } = useParams()
  // ?chunk=<chunk_id>: deep link from a search result or a citation straight to its chunk.
  const [searchParams] = useSearchParams()
  const focusChunk = searchParams.get('chunk')
  const [focusDone, setFocusDone] = useState(false)
  const [meta, setMeta] = useState<DocumentMeta | null>(null)
  const [parsed, setParsed] = useState<ParsedDocument | null>(null)
  const [markdown, setMarkdown] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [page, setPage] = useState(1)
  const [tab, setTab] = useState<Tab>('elements')
  const [reparseMode, setReparseMode] = useState<OcrMode>('auto')

  // elements tab
  const [selectedRef, setSelectedRef] = useState<string | null>(null)
  const [showFurniture, setShowFurniture] = useState(true)
  const [showInPicture, setShowInPicture] = useState(true)

  // chunks tab
  const [ours, setOurs] = useState<ChunkSet | null>(null)
  const [baseline, setBaseline] = useState<ChunkSet | null>(null)
  const [preview, setPreview] = useState<ChunkSet | null>(null)
  const [previewCfg, setPreviewCfg] = useState<ChunkingConfig | null>(null)
  const [mode, setMode] = useState<ChunkMode>('ours')
  const [selectedChunk, setSelectedChunk] = useState<string | null>(null)
  const [showEmbed, setShowEmbed] = useState(false)
  const [onlyThisPage, setOnlyThisPage] = useState(false)

  // Versions of what is loaded. Refs, not state: bookkeeping for effects, not rendering.
  const elementsVersion = useRef<string | null>(null)
  const chunksVersion = useRef<string | null>(null)
  const firstLoad = useRef(true)

  const loadMeta = useCallback(async () => {
    try {
      const m = await api.get(docId)
      setMeta(m)
      if (firstLoad.current) {
        firstLoad.current = false
        setReparseMode(m.ocr_mode)
      }
      // Elements change only when the document is (re)parsed.
      const ev = m.parse_started_at ?? m.created_at
      if (hasElements(m.status) && elementsVersion.current !== ev) {
        elementsVersion.current = ev
        setParsed(null)
        setMarkdown(null)
        setParsed(await api.elements(docId))
      }
      // Chunks change on every (re)chunk.
      if (hasChunks(m.status) && chunksVersion.current !== m.updated_at) {
        chunksVersion.current = m.updated_at
        const o = await api.chunks(docId)
        setOurs(o)
        setPreviewCfg((c) => c ?? o.config)
        setBaseline(await api.baselineChunks(docId).catch(() => null))
      }
    } catch (e) {
      setError((e as Error).message)
    }
  }, [docId])

  usePolling(loadMeta, 2000, meta === null || isActive(meta.status))

  useEffect(() => {
    if (tab === 'markdown' && markdown === null && meta && hasElements(meta.status)) {
      api.markdown(docId).then(setMarkdown, (e) => setError((e as Error).message))
    }
  }, [tab, markdown, meta, docId])

  // Live preview: debounce slider changes, cancel stale requests.
  useEffect(() => {
    if (mode !== 'preview' || !previewCfg || !meta || !hasElements(meta.status)) return
    const ctrl = new AbortController()
    const t = setTimeout(() => {
      api.previewChunks(docId, previewCfg, ctrl.signal).then(setPreview, (e) => {
        if ((e as Error).name !== 'AbortError') setError((e as Error).message)
      })
    }, 300)
    return () => {
      clearTimeout(t)
      ctrl.abort()
    }
  }, [mode, previewCfg, meta, docId])

  const chunkSet = mode === 'ours' ? ours : mode === 'baseline' ? baseline : preview

  // Apply the ?chunk= deep link once our chunks have loaded (during render, not in an
  // effect: it is derived state). ChunkCard scrolls itself into view when selected.
  if (focusChunk && !focusDone && ours) {
    setFocusDone(true)
    const ch = ours.chunks.find((c) => c.chunk_id === focusChunk)
    if (ch) {
      setTab('chunks')
      setMode('ours')
      setSelectedChunk(ch.chunk_id)
      if (ch.pages.length) setPage(ch.pages[0])
    }
  }

  // ---- derived
  const visibleElements = useMemo(
    () =>
      (parsed?.elements ?? []).filter(
        (e) => (showFurniture || e.layer !== 'furniture') && (showInPicture || !e.inside_picture),
      ),
    [parsed, showFurniture, showInPicture],
  )
  const hasPages = (parsed?.pages.length ?? 0) > 0
  const numPages = parsed?.pages.length ?? 0
  const pageInfo = parsed?.pages.find((p) => p.page === page)
  const pageElements = hasPages ? visibleElements.filter((e) => e.page === page) : visibleElements
  const labelCounts = useMemo(() => {
    const c: Record<string, number> = {}
    for (const e of parsed?.elements ?? []) c[e.label] = (c[e.label] ?? 0) + 1
    return Object.entries(c).sort((a, b) => b[1] - a[1])
  }, [parsed])

  function selectElement(ref: string) {
    setSelectedRef(ref)
    const el = parsed?.elements.find((e) => e.ref === ref)
    if (el?.page) setPage(el.page)
  }

  function selectChunk(id: string) {
    setSelectedChunk(id)
    const ch = chunkSet?.chunks.find((c) => c.chunk_id === id)
    if (ch && ch.pages.length && !ch.pages.includes(page)) setPage(ch.pages[0])
  }

  const boxes: Box[] =
    tab === 'chunks'
      ? (chunkSet?.chunks ?? []).flatMap((c) =>
          c.regions
            .filter((r) => r.page === page && r.bbox)
            .map((r) => ({
              key: `${c.chunk_id}:${r.ref}`,
              bbox: r.bbox as BBox,
              color: chunkTypeStyle(c.type).color,
              selected: c.chunk_id === selectedChunk,
              title: `#${c.seq} ${c.type} · ${c.token_count} tokens`,
              onClick: () => selectChunk(c.chunk_id),
            })),
        )
      : pageElements
          .filter((e) => e.bbox)
          .map((e) => ({
            key: e.ref,
            bbox: e.bbox as BBox,
            color: labelStyle(e.label).color,
            selected: e.ref === selectedRef,
            dashed: e.layer === 'furniture',
            title: `${e.label}${e.text ? `: ${e.text.slice(0, 80)}` : ''}`,
            onClick: () => selectElement(e.ref),
          }))

  const listedChunks = (chunkSet?.chunks ?? []).filter((c) => !onlyThisPage || c.pages.includes(page))

  // ---- actions
  async function run(action: () => Promise<DocumentMeta>, reset = false) {
    try {
      setMeta(await action())
      if (reset) {
        setParsed(null)
        setMarkdown(null)
        setOurs(null)
        setBaseline(null)
        setPreview(null)
        setSelectedRef(null)
        setSelectedChunk(null)
      }
    } catch (e) {
      setError((e as Error).message)
    }
  }

  if (error && !meta) return <Callout tone="bad">{error}</Callout>
  if (!meta)
    return (
      <div className="flex justify-center py-20">
        <Spinner />
      </div>
    )

  const busy = isActive(meta.status)

  return (
    <div className="space-y-6">
      {/* ---- header ---- */}
      <div>
        <Link to="/documents" className="inline-flex items-center gap-1 text-sm text-ink-3 hover:text-ink">
          <ChevronLeft className="size-4" /> Documents
        </Link>
        <div className="mt-2 flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0">
            <h1 className="font-display text-[26px] leading-tight font-bold tracking-[-0.02em] text-ink sm:text-[30px]" dir="auto">
              {meta.filename}
            </h1>
            <div className="mt-2 flex flex-wrap items-center gap-3 text-[13px] text-ink-3">
              <StatusBadge status={meta.status} />
              {meta.status === 'parsing' && meta.progress?.total_pages && (
                <span className="tabular-nums">
                  page {meta.progress.completed_pages} of {meta.progress.total_pages}
                </span>
              )}
              <a href={api.fileUrl(docId)} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 hover:text-ink">
                Open original <ExternalLink className="size-3.5" />
              </a>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <OcrSelect value={reparseMode} onChange={setReparseMode} disabled={busy} />
            <Button icon={RefreshCw} disabled={busy} onClick={() => void run(() => api.reparse(docId, reparseMode), true)}>
              Re-read
            </Button>
          </div>
        </div>
      </div>

      <Figures
        items={[
          { label: 'Pages', value: meta.num_pages ?? '—' },
          { label: 'Elements', value: meta.num_elements ?? '—', hint: 'Headings, paragraphs, tables… found by Docling' },
          { label: 'Tables', value: meta.num_tables ?? '—' },
          { label: 'Passages', value: meta.num_chunks ?? '—' },
          { label: 'Read in', value: formatSeconds(meta.parse_seconds), hint: `OCR mode: ${meta.ocr_mode}` },
          ...(meta.num_text_repairs ? [{ label: 'Text repairs', value: meta.num_text_repairs, hint: 'Split Arabic words re-joined' }] : []),
        ]}
      />

      {meta.error && <Callout tone={meta.status === 'failed' ? 'bad' : 'warn'}>{meta.error}</Callout>}
      {error && <Callout tone="bad">{error}</Callout>}

      {!parsed && (
        <div className="flex items-center justify-center gap-2 py-16 text-sm text-ink-3">
          {busy ? (
            <>
              <Spinner /> {meta.status}… this page updates by itself.
            </>
          ) : (
            'No parsed output.'
          )}
        </div>
      )}

      {parsed && (
        <div className="grid gap-6 lg:grid-cols-2">
          {/* ---- left: the page ---- */}
          <div className="lg:sticky lg:top-6 lg:self-start">
            {hasPages ? (
              <>
                <div className="mb-3 flex items-center justify-between">
                  <Button size="sm" icon={ChevronLeft} aria-label="Previous page" onClick={() => setPage((p) => Math.max(1, p - 1))} disabled={page <= 1} />
                  <span className="text-sm text-ink-2 tabular-nums">
                    Page {page} of {numPages}
                  </span>
                  <Button size="sm" icon={ChevronRight} aria-label="Next page" onClick={() => setPage((p) => Math.min(numPages, p + 1))} disabled={page >= numPages} />
                </div>
                <PageView docId={docId} page={page} hasImage={pageInfo?.has_image ?? false} boxes={boxes} />
              </>
            ) : (
              <div className="rounded-xl border border-dashed border-line-strong p-6 text-sm text-ink-2">
                This format has no fixed page layout (for example Word), so there are no pages or boxes to show.
                Citations point to section headings instead.
              </div>
            )}
          </div>

          {/* ---- right: tabs ---- */}
          <div className="min-w-0">
            <div role="tablist" className="mb-4 flex gap-5 border-b border-line">
              {(
                [
                  ['elements', `Elements${hasPages ? ` on page ${page}` : ''}`],
                  ['chunks', `Passages${meta.num_chunks !== null ? ` (${meta.num_chunks})` : ''}`],
                  ['markdown', 'Markdown'],
                ] as [Tab, string][]
              ).map(([t, label]) => (
                <button
                  key={t}
                  role="tab"
                  aria-selected={tab === t}
                  onClick={() => setTab(t)}
                  className={cx(
                    '-mb-px border-b-2 pb-2.5 text-sm font-medium transition-colors',
                    tab === t ? 'border-brand-ink text-ink' : 'border-transparent text-ink-3 hover:text-ink-2',
                  )}
                >
                  {label}
                </button>
              ))}
            </div>

            {tab === 'elements' && (
              <>
                <div className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-2 text-[13px] text-ink-2">
                  {labelCounts.map(([label, n]) => (
                    <span key={label} className="inline-flex items-center gap-1.5">
                      <span className="size-2 rounded-sm" style={{ background: labelStyle(label).color }} aria-hidden />
                      {labelStyle(label).name} <span className="text-ink-3 tabular-nums">{n}</span>
                    </span>
                  ))}
                </div>
                <div className="mb-4 flex flex-wrap gap-x-5 gap-y-2">
                  <Switch checked={showFurniture} onChange={setShowFurniture} label={<span className="text-ink-2">Headers and footers</span>} />
                  <Switch checked={showInPicture} onChange={setShowInPicture} label={<span className="text-ink-2">Text in pictures</span>} />
                </div>
                <div className="space-y-2">
                  {pageElements.length === 0 && <p className="text-sm text-ink-3">No elements on this page.</p>}
                  {pageElements.map((el) => (
                    <ElementCard key={el.ref} el={el} selected={el.ref === selectedRef} onSelect={() => selectElement(el.ref)} />
                  ))}
                </div>
              </>
            )}

            {tab === 'chunks' && (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center gap-2">
                  <Segmented<ChunkMode>
                    size="sm"
                    value={mode}
                    onChange={(m) => {
                      setMode(m)
                      setSelectedChunk(null)
                    }}
                    options={[
                      { value: 'ours', label: 'Ours', disabled: !hasChunks(meta.status) },
                      { value: 'baseline', label: 'Docling baseline', disabled: !baseline || !hasChunks(meta.status) },
                      { value: 'preview', label: 'Live preview' },
                    ]}
                  />
                  <div className="ml-auto flex gap-2">
                    <Button
                      size="sm"
                      disabled={busy}
                      onClick={() => void run(() => api.rechunk(docId))}
                      title="Split again with the server's settings, then re-index (no re-reading)"
                    >
                      Re-split
                    </Button>
                    <Button
                      size="sm"
                      disabled={busy || meta.num_chunks === null}
                      onClick={() => void run(() => api.reindex(docId))}
                      title="Re-embed the existing passages and replace them in the search index"
                    >
                      Re-index
                    </Button>
                  </div>
                </div>

                {mode === 'preview' && previewCfg && (
                  <PreviewControls cfg={previewCfg} onChange={setPreviewCfg} modelMax={ours?.model_max_tokens ?? 512} />
                )}

                {!chunkSet && (
                  <p className="text-sm text-ink-3">
                    {hasChunks(meta.status) || mode === 'preview' ? 'Loading passages…' : `Document is ${meta.status}.`}
                  </p>
                )}

                {chunkSet && (
                  <>
                    <ChunkStatsTiles set={chunkSet} />
                    {mode === 'ours' && ours && baseline && (
                      <details className="rounded-xl border border-line bg-surface px-4 py-3">
                        <summary className="cursor-pointer text-sm font-medium text-ink-2">
                          Compare with Docling's own chunker
                        </summary>
                        <div className="mt-3">
                          <CompareTable ours={ours} baseline={baseline} />
                        </div>
                      </details>
                    )}
                    <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
                      <Switch
                        checked={showEmbed}
                        onChange={setShowEmbed}
                        label={<span className="text-ink-2">Show what the model reads</span>}
                      />
                      {hasPages && (
                        <Switch
                          checked={onlyThisPage}
                          onChange={setOnlyThisPage}
                          label={<span className="text-ink-2">Only page {page}</span>}
                        />
                      )}
                      <span className="ml-auto text-[13px] text-ink-3">{chunkSet.model}</span>
                    </div>
                    <div className="space-y-2">
                      {listedChunks.map((c) => (
                        <div key={c.chunk_id} id={`chunk-${c.chunk_id}`} className="scroll-mt-6">
                          <ChunkCard
                            chunk={c}
                            set={chunkSet}
                            selected={c.chunk_id === selectedChunk}
                            showEmbed={showEmbed}
                            onSelect={() => selectChunk(c.chunk_id)}
                          />
                        </div>
                      ))}
                    </div>
                  </>
                )}
              </div>
            )}

            {tab === 'markdown' && (
              <pre
                dir="auto"
                className="scrollbar-thin max-h-[80vh] overflow-auto rounded-xl border border-line bg-surface p-4 font-mono text-[12.5px] whitespace-pre-wrap text-ink"
              >
                {markdown ?? 'Loading…'}
              </pre>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
