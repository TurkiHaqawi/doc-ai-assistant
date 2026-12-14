import { FileText, Trash2, Upload } from 'lucide-react'
import { useCallback, useRef, useState } from 'react'
import { Link } from 'react-router'
import { StatusBadge } from '../components/Badge'
import { OcrSelect } from '../components/OcrSelect'
import { Button, Callout, ConfirmDialog, EmptyState, Figures, Meter, PageHeader, Spinner, Switch } from '../components/ui'
import { cx } from '../lib/cx'
import { api, type DocumentMeta, hasElements, isActive, isRunning, type OcrMode } from '../lib/api'
import { formatBytes, formatDate, formatSeconds } from '../lib/format'
import { OCR_HELP } from '../lib/ocr'
import { usePolling } from '../lib/usePolling'

const ACCEPT = '.pdf,.docx,.pptx,.png,.jpg,.jpeg,.tif,.tiff'

function Progress({ doc }: { doc: DocumentMeta }) {
  const p = doc.progress
  if (doc.status !== 'parsing' || !p?.total_pages) return null
  return (
    <div className="mt-2 w-36">
      <Meter value={p.completed_pages / p.total_pages} />
      <p className="mt-1 text-[12px] text-ink-3 tabular-nums">
        page {p.completed_pages} of {p.total_pages}
      </p>
    </div>
  )
}

type Pending = { kind: 'cloud' | 'delete'; doc: DocumentMeta } | null

export default function DocumentsPage() {
  const [docs, setDocs] = useState<DocumentMeta[] | null>(null)
  const [ocr, setOcr] = useState<OcrMode>('auto')
  const [dragging, setDragging] = useState(false)
  const [uploading, setUploading] = useState(0)
  const [messages, setMessages] = useState<{ tone: 'bad' | 'info'; text: string }[]>([])
  const [pending, setPending] = useState<Pending>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  const refresh = useCallback(async () => {
    try {
      setDocs(await api.list())
    } catch (e) {
      setMessages([{ tone: 'bad', text: `Could not load documents: ${(e as Error).message}` }])
    }
  }, [])

  // Poll fast while something is queued or running, slowly otherwise.
  const anyActive = docs?.some((d) => isActive(d.status)) ?? true
  usePolling(refresh, anyActive ? 2000 : 15000)

  async function uploadFiles(files: FileList | File[]) {
    const list = Array.from(files)
    if (!list.length) return
    setMessages([])
    setUploading((n) => n + list.length)
    for (const file of list) {
      try {
        const { meta, duplicate } = await api.upload(file, ocr)
        if (duplicate)
          setMessages((m) => [...m, { tone: 'info', text: `“${file.name}” is identical to “${meta.filename}”, already uploaded.` }])
      } catch (e) {
        setMessages((m) => [...m, { tone: 'bad', text: `${file.name}: ${(e as Error).message}` }])
      } finally {
        setUploading((n) => n - 1)
      }
    }
    void refresh()
  }

  async function setCloud(doc: DocumentMeta, allowed: boolean) {
    try {
      await api.setCloud(doc.doc_id, allowed)
    } catch (e) {
      setMessages([{ tone: 'bad', text: (e as Error).message }])
    }
    void refresh()
  }

  async function remove(doc: DocumentMeta) {
    try {
      await api.remove(doc.doc_id)
    } catch (e) {
      setMessages([{ tone: 'bad', text: (e as Error).message }])
    }
    void refresh()
  }

  const total = (f: (d: DocumentMeta) => number | null) => (docs ?? []).reduce((n, d) => n + (f(d) ?? 0), 0)

  return (
    <div
      className="relative space-y-8"
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node)) setDragging(false)
      }}
      onDrop={(e) => {
        e.preventDefault()
        setDragging(false)
        void uploadFiles(e.dataTransfer.files)
      }}
    >
      <PageHeader
        title="Documents"
        description="Each file is read, split into passages and indexed on this machine. Choose per document whether its passages may be sent to the cloud model."
        actions={
          <>
            <OcrSelect value={ocr} onChange={setOcr} />
            <Button variant="primary" icon={Upload} loading={uploading > 0} onClick={() => inputRef.current?.click()}>
              {uploading > 0 ? `Uploading ${uploading}…` : 'Upload'}
            </Button>
            <input
              ref={inputRef}
              type="file"
              multiple
              accept={ACCEPT}
              className="hidden"
              onChange={(e) => {
                if (e.target.files) void uploadFiles(e.target.files)
                e.target.value = ''
              }}
            />
          </>
        }
      />

      {docs && docs.length > 0 && (
        <Figures
          items={[
            { label: 'Documents', value: docs.length },
            { label: 'Pages', value: total((d) => d.num_pages).toLocaleString() },
            { label: 'Passages indexed', value: total((d) => d.num_chunks).toLocaleString() },
            {
              label: 'May use the cloud',
              value: `${docs.filter((d) => d.allow_cloud).length} of ${docs.length}`,
              hint: 'Documents whose best-matching passages may be sent to the cloud model',
            },
          ]}
        />
      )}

      {/* ---- drop zone ---- */}
      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        className={cx(
          'flex w-full flex-col items-center justify-center gap-1 rounded-xl border-2 border-dashed px-6 py-6 text-center transition-colors',
          dragging ? 'border-brand-ink bg-hl' : 'border-line-strong hover:border-ink-3 hover:bg-subtle',
        )}
      >
        <span className="inline-flex items-center gap-2 text-sm font-medium text-ink">
          <Upload className="size-4" /> Drop files anywhere on this page, or click to choose
        </span>
        <span className="text-[13px] text-ink-3">PDF, Word, PowerPoint, PNG, JPG or TIFF · {OCR_HELP[ocr]}</span>
      </button>

      {messages.map((m, i) => (
        <Callout key={i} tone={m.tone}>
          {m.text}
        </Callout>
      ))}

      {/* ---- list ---- */}
      {docs === null ? (
        <div className="flex justify-center py-10">
          <Spinner />
        </div>
      ) : docs.length === 0 ? (
        <EmptyState icon={FileText} title="No documents yet">
          Upload a file above. It stays on this machine; nothing is sent anywhere until you allow it.
        </EmptyState>
      ) : (
        <div className="overflow-x-auto rounded-xl border border-line">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-line bg-subtle text-left text-[13px] text-ink-3">
                <th className="px-4 py-2.5 font-medium">Document</th>
                <th className="hidden px-4 py-2.5 font-medium sm:table-cell">Status</th>
                <th className="hidden px-4 py-2.5 text-right font-medium md:table-cell">Pages</th>
                <th className="hidden px-4 py-2.5 text-right font-medium md:table-cell">Passages</th>
                <th className="px-4 py-2.5 font-medium" title="May this document's passages be sent to the cloud model?">
                  <span className="sm:hidden">Cloud</span>
                  <span className="hidden sm:inline">Cloud answers</span>
                </th>
                <th className="w-12 px-2 py-2.5" />
              </tr>
            </thead>
            <tbody className="divide-y divide-line bg-surface">
              {docs.map((d) => (
                <tr key={d.doc_id} className="align-top">
                  <td className="px-4 py-3.5">
                    <div className="flex gap-3">
                      <span className="mt-0.5 grid size-8 shrink-0 place-items-center rounded-lg bg-subtle text-ink-2">
                        <FileText className="size-4" />
                      </span>
                      <div className="min-w-0">
                        {hasElements(d.status) ? (
                          <Link
                            to={`/documents/${d.doc_id}`}
                            className="font-medium text-ink hover:text-brand-ink hover:underline"
                            dir="auto"
                          >
                            {d.filename}
                          </Link>
                        ) : (
                          <span className="font-medium text-ink" dir="auto">
                            {d.filename}
                          </span>
                        )}
                        <div className="mt-1.5 sm:hidden">
                          <StatusBadge status={d.status} />
                          <Progress doc={d} />
                        </div>
                        <p className="mt-0.5 text-[13px] text-ink-3">
                          {formatBytes(d.size_bytes)} · added {formatDate(d.created_at)}
                          {d.parse_seconds != null && ` · read in ${formatSeconds(d.parse_seconds)}`}
                        </p>
                        {d.error && (
                          <p className={cx('mt-1 max-w-lg text-[13px] break-words', d.status === 'failed' ? 'text-bad' : 'text-warn')}>
                            {d.error}
                          </p>
                        )}
                      </div>
                    </div>
                  </td>
                  <td className="hidden px-4 py-3.5 sm:table-cell">
                    <StatusBadge status={d.status} />
                    <Progress doc={d} />
                  </td>
                  <td className="hidden px-4 py-3.5 text-right text-ink-2 tabular-nums md:table-cell">{d.num_pages ?? '—'}</td>
                  <td className="hidden px-4 py-3.5 text-right text-ink-2 tabular-nums md:table-cell">{d.num_chunks ?? '—'}</td>
                  <td className="px-4 py-3.5">
                    <Switch
                      checked={d.allow_cloud}
                      onChange={(on) => (on ? setPending({ kind: 'cloud', doc: d }) : void setCloud(d, false))}
                      label={<span className={cx('sr-only sm:not-sr-only', d.allow_cloud ? 'text-ink' : 'text-ink-3')}>{d.allow_cloud ? 'Allowed' : 'Local only'}</span>}
                      title={
                        d.allow_cloud
                          ? 'Best-matching passages may be sent to the cloud model. Switch off to keep this document local.'
                          : 'Never sent anywhere. Switch on to let its best-matching passages reach the cloud model.'
                      }
                    />
                  </td>
                  <td className="px-2 py-3">
                    <Button
                      variant="danger"
                      size="sm"
                      icon={Trash2}
                      aria-label={`Delete ${d.filename}`}
                      title="Delete"
                      disabled={isRunning(d.status)}
                      onClick={() => setPending({ kind: 'delete', doc: d })}
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <ConfirmDialog
        open={pending?.kind === 'cloud'}
        title="Allow cloud answers for this document?"
        confirmLabel="Allow"
        onConfirm={() => pending && void setCloud(pending.doc, true)}
        onClose={() => setPending(null)}
      >
        <p dir="auto" className="font-medium text-ink">
          {pending?.doc.filename}
        </p>
        <p>
          When a question matches this document, its few best passages (never the whole file) are sent to the cloud
          model to write the answer. Every send is logged on the Privacy page.
        </p>
        <p>Over many questions, different passages add up. Keep personal documents such as bills local.</p>
      </ConfirmDialog>

      <ConfirmDialog
        open={pending?.kind === 'delete'}
        title="Delete this document?"
        confirmLabel="Delete"
        danger
        onConfirm={() => pending && void remove(pending.doc)}
        onClose={() => setPending(null)}
      >
        <p dir="auto" className="font-medium text-ink">
          {pending?.doc.filename}
        </p>
        <p>The file, its parsed output and its search index entries are removed from this machine.</p>
      </ConfirmDialog>
    </div>
  )
}
