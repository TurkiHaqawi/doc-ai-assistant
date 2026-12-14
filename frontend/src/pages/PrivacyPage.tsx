import { Cloud, HardDrive, ShieldCheck } from 'lucide-react'
import { useCallback, useMemo, useState } from 'react'
import { Link } from 'react-router'
import { ConfirmDialog, EmptyState, Figures, Meter, PageHeader, Panel, SectionTitle, Spinner, Switch } from '../components/ui'
import { cx } from '../lib/cx'
import { api, type AuditEntry, type DocumentMeta, type Exposure } from '../lib/api'
import { formatDate, modelName, shortDate } from '../lib/format'
import { usePolling } from '../lib/usePolling'

const AUDIT_MAX = 500 // the API's limit

const STAYS = [
  'Your files and their parsed text',
  'Splitting into passages and the embeddings',
  'The search index (Qdrant) and the reranker',
  'Answers written by the local model',
]
const LEAVES = [
  'The question you asked',
  'The few best-matching passages of documents you allowed, titled "Document 1" rather than by file name',
]

export default function PrivacyPage() {
  const [docs, setDocs] = useState<DocumentMeta[] | null>(null)
  const [audit, setAudit] = useState<AuditEntry[] | null>(null)
  const [exposed, setExposed] = useState<Exposure[]>([])
  const [pending, setPending] = useState<DocumentMeta | null>(null)

  const refresh = useCallback(async () => {
    const [d, a, x] = await Promise.all([
      api.list(),
      api.llmAudit(AUDIT_MAX).catch(() => []),
      api.exposure().catch(() => []),
    ])
    setDocs(d)
    setAudit(a)
    setExposed(x)
  }, [])
  usePolling(refresh, 15000)

  const exposure = useMemo(() => new Map(exposed.map((e) => [e.doc_id, e])), [exposed])
  const names = useMemo(() => new Map((docs ?? []).map((d) => [d.doc_id, d.filename])), [docs])

  async function setCloud(doc: DocumentMeta, allowed: boolean) {
    await api.setCloud(doc.doc_id, allowed).catch(() => {})
    void refresh()
  }

  if (!docs || !audit)
    return (
      <div className="flex justify-center py-20">
        <Spinner />
      </div>
    )

  const chars = audit.reduce((n, r) => n + r.chars_sent, 0)
  const capped = audit.length >= AUDIT_MAX

  return (
    <div className="space-y-10">
      <PageHeader
        title="Privacy"
        description="Everything runs on this machine except writing answers with the cloud model. This page shows what may leave, and exactly what already has."
      />

      <Figures
        items={[
          { label: 'May use the cloud', value: `${docs.filter((d) => d.allow_cloud).length} of ${docs.length}` },
          { label: 'Cloud requests', value: `${audit.length}${capped ? '+' : ''}` },
          { label: 'Characters sent', value: `${chars.toLocaleString()}${capped ? '+' : ''}` },
          { label: 'Last request', value: audit[0] ? shortDate(audit[0].ts) : 'never', hint: audit[0] ? formatDate(audit[0].ts) : undefined },
        ]}
      />

      <div className="grid gap-4 md:grid-cols-2">
        <Panel className="p-5">
          <h2 className="flex items-center gap-2 font-display text-[17px] font-semibold text-ink">
            <HardDrive className="size-[18px] text-brand-ink" /> Always stays on this machine
          </h2>
          <ul className="mt-3 space-y-1.5 text-sm text-ink-2">
            {STAYS.map((s) => (
              <li key={s} className="flex gap-2">
                <span className="mt-2 size-1.5 shrink-0 rounded-full bg-brand-ink" />
                {s}
              </li>
            ))}
          </ul>
        </Panel>
        <Panel className="p-5">
          <h2 className="flex items-center gap-2 font-display text-[17px] font-semibold text-ink">
            <Cloud className="size-[18px] text-warn" /> May leave, only for cloud-allowed documents
          </h2>
          <ul className="mt-3 space-y-1.5 text-sm text-ink-2">
            {LEAVES.map((s) => (
              <li key={s} className="flex gap-2">
                <span className="mt-2 size-1.5 shrink-0 rounded-full bg-warn" />
                {s}
              </li>
            ))}
          </ul>
          <p className="mt-3 text-[13px] text-ink-3">
            Each question sends different passages, so they add up. The meter below shows how much of each document has
            been sent so far.
          </p>
        </Panel>
      </div>

      {/* ---- per document ---- */}
      <section>
        <SectionTitle aside="measured from the local audit log">Per document</SectionTitle>
        <div className="overflow-x-auto rounded-xl border border-line">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-line bg-subtle text-left text-[13px] text-ink-3">
                <th className="px-4 py-2.5 font-medium">Document</th>
                <th className="px-4 py-2.5 font-medium">Cloud answers</th>
                <th className="min-w-56 px-4 py-2.5 font-medium">Sent so far</th>
                <th className="hidden px-4 py-2.5 font-medium sm:table-cell">Last sent</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line bg-surface">
              {docs.map((d) => {
                const e = exposure.get(d.doc_id)
                const total = e?.total_chunks || d.num_chunks || 0
                const share = e && total ? e.sent_chunks / total : 0
                return (
                  <tr key={d.doc_id}>
                    <td className="px-4 py-3">
                      <Link to={`/documents/${d.doc_id}`} className="font-medium text-ink hover:text-brand-ink hover:underline" dir="auto">
                        {d.filename}
                      </Link>
                    </td>
                    <td className="px-4 py-3">
                      <Switch
                        checked={d.allow_cloud}
                        onChange={(on) => (on ? setPending(d) : void setCloud(d, false))}
                        label={<span className={d.allow_cloud ? 'text-ink' : 'text-ink-3'}>{d.allow_cloud ? 'Allowed' : 'Local only'}</span>}
                      />
                    </td>
                    <td className="px-4 py-3">
                      {e ? (
                        <div className="flex items-center gap-3">
                          <Meter value={share} tone={share >= 0.5 ? 'bad' : share >= 0.2 ? 'warn' : 'brand'} className="w-28" />
                          <span className="text-[13px] text-ink-2 tabular-nums">
                            {e.sent_chunks} of {total} passages ({Math.round(share * 100)}%)
                          </span>
                        </div>
                      ) : (
                        <span className="text-[13px] text-ink-3">nothing</span>
                      )}
                    </td>
                    <td className="hidden px-4 py-3 text-[13px] text-ink-3 sm:table-cell">{e?.last_sent ? formatDate(e.last_sent) : '—'}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* ---- audit log ---- */}
      <section>
        <SectionTitle aside={capped ? `latest ${AUDIT_MAX}` : `${audit.length} requests`}>Cloud request log</SectionTitle>
        {audit.length === 0 ? (
          <Panel>
            <EmptyState icon={ShieldCheck} title="Nothing has left this machine">
              When the cloud model answers a question, the request is recorded here: the question, which passages were
              sent and how many characters.
            </EmptyState>
          </Panel>
        ) : (
          <div className="overflow-x-auto rounded-xl border border-line">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-line bg-subtle text-left text-[13px] text-ink-3">
                  <th className="px-4 py-2.5 font-medium whitespace-nowrap">When</th>
                  <th className="px-4 py-2.5 font-medium">Question</th>
                  <th className="hidden px-4 py-2.5 font-medium lg:table-cell">Document</th>
                  <th className="px-4 py-2.5 text-right font-medium">Passages</th>
                  <th className="px-4 py-2.5 text-right font-medium">Characters</th>
                  <th className="hidden px-4 py-2.5 font-medium md:table-cell">Model</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line bg-surface">
                {audit.map((r, i) => (
                  <tr key={i} className={cx(!r.ok && 'text-ink-3')}>
                    <td className="px-4 py-2.5 text-[13px] whitespace-nowrap text-ink-3">{formatDate(r.ts)}</td>
                    <td className="px-4 py-2.5 text-ink">
                      <p dir="auto">{r.question}</p>
                      {!r.ok && <p className="text-[13px] text-bad">Failed: no answer came back</p>}
                    </td>
                    <td className="hidden max-w-64 truncate px-4 py-2.5 text-[13px] text-ink-2 lg:table-cell" dir="auto">
                      {r.doc_ids.map((d) => names.get(d) ?? 'deleted document').join(', ')}
                    </td>
                    <td className="px-4 py-2.5 text-right tabular-nums">{r.chunk_ids.length}</td>
                    <td className="px-4 py-2.5 text-right tabular-nums">{r.chars_sent.toLocaleString()}</td>
                    <td className="hidden px-4 py-2.5 text-[13px] whitespace-nowrap text-ink-3 md:table-cell">{modelName(r.model)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <ConfirmDialog
        open={pending !== null}
        title="Allow cloud answers for this document?"
        confirmLabel="Allow"
        onConfirm={() => pending && void setCloud(pending, true)}
        onClose={() => setPending(null)}
      >
        <p dir="auto" className="font-medium text-ink">
          {pending?.filename}
        </p>
        <p>
          Its best-matching passages (never the whole file) may be sent to the cloud model when a question matches it.
          Keep personal documents such as bills local.
        </p>
      </ConfirmDialog>
    </div>
  )
}
