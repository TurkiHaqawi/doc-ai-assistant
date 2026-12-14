import { type ReactNode, useState } from 'react'
import { Callout, Dot, PageHeader, Panel } from '../components/ui'
import { getHealth, type HealthResult } from '../lib/api'
import { modelName } from '../lib/format'
import { useModels } from '../lib/useModels'
import { usePolling } from '../lib/usePolling'

const POLL_MS = 5000

function Row({ label, detail, on, children }: { label: string; detail: string; on: boolean | null; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 px-5 py-4">
      <Dot on={on} />
      <div className="min-w-40 flex-1">
        <p className="font-medium text-ink">{label}</p>
        <p className="text-[13px] text-ink-3">{detail}</p>
      </div>
      <div className="text-sm text-ink-2">{children}</div>
    </div>
  )
}

export default function StatusPage() {
  const [result, setResult] = useState<HealthResult | null>(null)
  const [checkedAt, setCheckedAt] = useState<Date | null>(null)
  const models = useModels()

  usePolling(async () => {
    setResult(await getHealth())
    setCheckedAt(new Date())
  }, POLL_MS)

  const apiUp = result === null ? null : result.kind !== 'api-down'
  const health = result && result.kind !== 'api-down' ? result.health : null
  const qdrantUp = health ? health.qdrant === 'up' : null

  return (
    <div className="max-w-3xl space-y-8">
      <PageHeader
        title="System"
        description={`The services behind the assistant. ${checkedAt ? `Checked ${checkedAt.toLocaleTimeString()}, ` : ''}refreshes every ${POLL_MS / 1000} s.`}
      />

      <Panel className="divide-y divide-line">
        <Row label="API" detail="FastAPI backend: upload, search, answers" on={apiUp}>
          {apiUp === null ? 'checking…' : apiUp ? 'Up' : 'Down'}
        </Row>
        <Row label="Search index" detail="Qdrant vector database" on={qdrantUp}>
          {qdrantUp === null ? 'unknown' : qdrantUp ? 'Up' : `Down${health?.detail ? `: ${health.detail}` : ''}`}
        </Row>
        <Row label="Collections" detail="Where the passages and their vectors are stored" on={health ? health.collections.length > 0 : null}>
          <span className="font-mono text-[13px]">{health?.collections.join(', ') || '—'}</span>
        </Row>
        <Row
          label="Cloud answer model"
          detail="Used only for documents you allowed"
          on={models ? models.cloud.available : null}
        >
          {models ? (models.cloud.available ? modelName(models.cloud.model) : 'No API key') : '—'}
        </Row>
        <Row label="Local answer model" detail="Ollama, on this machine" on={models ? models.local.available : null}>
          {models ? (models.local.available ? models.local.model : 'Not running') : '—'}
        </Row>
      </Panel>

      {result?.kind === 'api-down' && (
        <Callout tone="bad">
          <span className="font-mono text-[13px]">{result.error}</span>
        </Callout>
      )}
    </div>
  )
}
