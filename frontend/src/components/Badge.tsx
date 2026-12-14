import { CheckCircle2, Clock, Loader2, XCircle } from 'lucide-react'
import type { DocStatus } from '../lib/api'
import { Pill } from './ui'

const LABEL: Record<DocStatus, string> = {
  queued: 'Queued',
  parsing: 'Reading',
  parsed: 'Waiting to split',
  chunking: 'Splitting',
  chunked: 'Waiting to index',
  indexing: 'Indexing',
  indexed: 'Ready',
  failed: 'Failed',
}

/** Pipeline status: icon + words, so it reads without colour. */
export function StatusBadge({ status }: { status: DocStatus }) {
  if (status === 'indexed') return <Pill tone="ok" icon={CheckCircle2}>{LABEL[status]}</Pill>
  if (status === 'failed') return <Pill tone="bad" icon={XCircle}>{LABEL[status]}</Pill>
  const running = status === 'parsing' || status === 'chunking' || status === 'indexing'
  return (
    <Pill tone="info" icon={running ? () => <Loader2 className="size-3.5 animate-spin" /> : Clock} title={`Pipeline stage: ${status}`}>
      {LABEL[status]}
    </Pill>
  )
}
