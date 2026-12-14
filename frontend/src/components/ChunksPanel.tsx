import { AlertTriangle, CheckCircle2 } from 'lucide-react'
import { useEffect, useRef } from 'react'
import type { Chunk, ChunkingConfig, ChunkSet } from '../lib/api'
import { pagesLabel } from '../lib/format'
import { chunkTypeStyle } from '../lib/labels'
import { Figures, Switch } from './ui'
import { cx } from '../lib/cx'

export type ChunkMode = 'ours' | 'baseline' | 'preview'

// ------------------------------------------------------------------ stats
export function ChunkStatsTiles({ set }: { set: ChunkSet }) {
  const s = set.stats
  return (
    <Figures
      items={[
        { label: 'Passages', value: s.count, hint: Object.entries(s.by_type).map(([k, v]) => `${v} ${k}`).join(' · ') },
        { label: 'Avg tokens', value: Math.round(s.tokens_avg), hint: `smallest ${s.tokens_min}` },
        { label: 'Largest', value: s.tokens_max, hint: `budget ${set.config.max_tokens}` },
        {
          label: `Over ${set.model_max_tokens} limit`,
          value: (
            <span className={cx('inline-flex items-center gap-1.5', s.over_model_limit ? 'text-bad' : '')}>
              {s.over_model_limit ? <AlertTriangle className="size-5" /> : <CheckCircle2 className="size-5 text-ok" />}
              {s.over_model_limit}
            </span>
          ),
          hint: s.over_model_limit ? 'These passages would be cut off by the embedding model' : 'Nothing is cut off',
        },
      ]}
    />
  )
}

/** Ours vs baseline as a small table: exact values, readable without colour. */
export function CompareTable({ ours, baseline }: { ours: ChunkSet; baseline: ChunkSet }) {
  const rows: [string, (s: ChunkSet) => string][] = [
    ['Passages', (s) => String(s.stats.count)],
    ['Avg tokens', (s) => String(Math.round(s.stats.tokens_avg))],
    ['Max tokens', (s) => String(s.stats.tokens_max)],
    ['Tables / figures', (s) => `${s.stats.by_type.table ?? 0} / ${s.stats.by_type.figure ?? 0}`],
    ['With a section path', (s) => `${s.chunks.filter((c) => c.section_path.length > 0).length}`],
    ['Over model limit', (s) => String(s.stats.over_model_limit)],
  ]
  return (
    <table className="w-full text-[13px]">
      <thead className="text-left text-ink-3">
        <tr>
          <th className="py-1.5 font-medium" />
          <th className="py-1.5 text-right font-medium">Ours ({ours.chunker})</th>
          <th className="py-1.5 text-right font-medium">Docling baseline ({baseline.chunker})</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-line text-ink">
        {rows.map(([label, f]) => (
          <tr key={label}>
            <td className="py-1.5 text-ink-2">{label}</td>
            <td className="py-1.5 text-right tabular-nums">{f(ours)}</td>
            <td className="py-1.5 text-right tabular-nums">{f(baseline)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

// ------------------------------------------------------------------ preview controls
export function PreviewControls({
  cfg,
  onChange,
  modelMax,
}: {
  cfg: ChunkingConfig
  onChange: (c: ChunkingConfig) => void
  modelMax: number
}) {
  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-3 rounded-xl border border-line bg-subtle px-4 py-3 text-sm">
      <label className="flex items-center gap-3">
        <span className="text-ink-2">Max tokens</span>
        <input
          type="range"
          min={48}
          max={modelMax}
          step={8}
          value={cfg.max_tokens}
          onChange={(e) => onChange({ ...cfg, max_tokens: Number(e.target.value) })}
          className="w-40 accent-[var(--color-brand-ink)]"
        />
        <span className="w-9 font-mono text-[13px] text-ink tabular-nums">{cfg.max_tokens}</span>
      </label>
      <Switch
        checked={cfg.include_figures}
        onChange={(v) => onChange({ ...cfg, include_figures: v })}
        label={<span className="text-ink-2">Text inside pictures</span>}
      />
      <span className="text-[13px] text-ink-3">Preview only: not saved, not indexed.</span>
    </div>
  )
}

// ------------------------------------------------------------------ chunk card
function TokenMeter({ tokens, budget, modelMax }: { tokens: number; budget: number; modelMax: number }) {
  const pct = Math.min(100, (tokens / modelMax) * 100)
  const budgetPct = Math.min(100, (budget / modelMax) * 100)
  const over = tokens > modelMax
  return (
    <div className="flex items-center gap-2" title={`${tokens} tokens · budget ${budget} · model limit ${modelMax}`}>
      <div className="relative h-1.5 w-24 rounded-full bg-subtle ring-1 ring-line ring-inset" aria-hidden>
        <div className={cx('h-full rounded-full', over ? 'bg-bad' : 'bg-brand-ink')} style={{ width: `${pct}%` }} />
        {/* tick: the chunking budget, on the scale of the model's hard limit */}
        <div className="absolute -top-0.5 h-2.5 w-0.5 rounded bg-ink-3" style={{ left: `${budgetPct}%` }} />
      </div>
      <span className="text-[12px] text-ink-3 tabular-nums">
        {tokens}
        {over && <span className="ml-1 font-medium text-bad">cut off</span>}
      </span>
    </div>
  )
}

export function ChunkCard({
  chunk,
  set,
  selected,
  showEmbed,
  onSelect,
}: {
  chunk: Chunk
  set: ChunkSet
  selected: boolean
  showEmbed: boolean
  onSelect: () => void
}) {
  const ref = useRef<HTMLDivElement>(null)
  const style = chunkTypeStyle(chunk.type)
  useEffect(() => {
    if (selected) ref.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [selected])
  const body = showEmbed ? chunk.embed_text : chunk.text

  return (
    <div
      ref={ref}
      onClick={onSelect}
      className={cx(
        'cursor-pointer rounded-xl border bg-surface p-4 transition-[border-color,box-shadow]',
        selected ? 'border-brand-ink shadow-[0_0_0_3px] shadow-brand-ink/15' : 'border-line hover:border-line-strong',
      )}
    >
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[13px]">
        <span className="font-mono text-ink-3">#{chunk.seq}</span>
        <span className="inline-flex items-center gap-1.5 text-ink-2">
          <span className="size-2 rounded-sm" style={{ background: style.color }} aria-hidden />
          {chunk.type}
        </span>
        <span className="text-ink-3 uppercase">{chunk.lang}</span>
        {chunk.pages.length > 0 && <span className="text-ink-3">{pagesLabel(chunk.pages)}</span>}
        <span className="ml-auto">
          <TokenMeter tokens={chunk.token_count} budget={set.config.max_tokens} modelMax={set.model_max_tokens} />
        </span>
      </div>
      <p className="mt-2 text-[13px] text-ink-3" dir="auto">
        {chunk.section_path.length ? chunk.section_path.join(' › ') : 'no section'}
      </p>
      <pre
        dir="auto"
        className={cx(
          'mt-1.5 font-sans text-sm whitespace-pre-wrap text-ink',
          chunk.type === 'table' && 'overflow-x-auto font-mono text-[12.5px] whitespace-pre',
          showEmbed && 'rounded-lg bg-hl p-2 text-hl-ink',
        )}
      >
        {body}
      </pre>
    </div>
  )
}
