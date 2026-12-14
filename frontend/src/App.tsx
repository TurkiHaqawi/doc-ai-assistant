import { Activity, FileStack, MessageSquareText, ScanSearch, ShieldCheck } from 'lucide-react'
import { type ComponentType, useState } from 'react'
import { Navigate, NavLink, Route, Routes, useLocation } from 'react-router'
import { Dot } from './components/ui'
import { cx } from './lib/cx'
import { getHealth, type HealthResult } from './lib/api'
import { modelName } from './lib/format'
import { useModels } from './lib/useModels'
import { usePolling } from './lib/usePolling'
import AskPage from './pages/AskPage'
import DocumentsPage from './pages/DocumentsPage'
import InspectorPage from './pages/InspectorPage'
import PrivacyPage from './pages/PrivacyPage'
import SearchPage from './pages/SearchPage'
import StatusPage from './pages/StatusPage'

const NAV: { to: string; label: string; icon: ComponentType<{ className?: string }>; end?: boolean }[] = [
  { to: '/', label: 'Ask', icon: MessageSquareText, end: true },
  { to: '/documents', label: 'Documents', icon: FileStack },
  { to: '/search', label: 'Retrieval lab', icon: ScanSearch },
  { to: '/privacy', label: 'Privacy', icon: ShieldCheck },
  { to: '/system', label: 'System', icon: Activity },
]

function Mark() {
  // A page with a folded corner and a highlighted line: a cited passage.
  return (
    <span className="grid size-8 place-items-center rounded-lg bg-lime">
      <svg viewBox="0 0 24 24" className="size-[18px]" fill="none" aria-hidden>
        <path d="M6 3h8l4 4v14H6z" stroke="#00463c" strokeWidth="1.8" strokeLinejoin="round" />
        <path d="M14 3v4h4" stroke="#00463c" strokeWidth="1.8" strokeLinejoin="round" />
        <rect x="8.5" y="11" width="7" height="2.6" rx="1" fill="#00463c" />
        <path d="M8.5 16.5h5" stroke="#00463c" strokeWidth="1.6" strokeLinecap="round" />
      </svg>
    </span>
  )
}

function useHealth() {
  const [h, setH] = useState<HealthResult | null>(null)
  usePolling(async () => setH(await getHealth()), 15000)
  return h
}

function SidebarStatus() {
  const models = useModels()
  const health = useHealth()
  const searchUp = health === null ? null : health.kind === 'ok'
  const rows: [string, boolean | null, string][] = [
    [
      models?.cloud.available ? modelName(models.cloud.model) : 'Cloud model',
      models ? models.cloud.available : null,
      models?.cloud.available ? 'Answers from cloud-allowed documents' : 'No API key configured',
    ],
    [
      models?.local.model ? `${models.local.model} (local)` : 'Local model',
      models ? models.local.available : null,
      models?.local.available ? 'Runs on this machine' : 'Not running: start the ollama container',
    ],
    ['Search index', searchUp, searchUp ? 'Qdrant is up' : 'Qdrant or the API is down'],
  ]
  return (
    <div className="space-y-2 text-[13px]">
      {rows.map(([label, on, title]) => (
        <div key={label} title={title} className="flex items-center gap-2 text-white/75">
          <Dot on={on} />
          <span className="truncate">{label}</span>
        </div>
      ))}
    </div>
  )
}

function NavItem({ to, label, icon: Icon, end, compact }: (typeof NAV)[number] & { compact?: boolean }) {
  return (
    <NavLink
      to={to}
      end={end}
      className={({ isActive }) =>
        cx(
          'flex items-center gap-2.5 rounded-lg font-medium transition-colors',
          compact ? 'h-9 shrink-0 px-3 text-sm' : 'h-10 px-3 text-[15px]',
          isActive ? 'bg-lime text-lime-ink' : 'text-white/80 hover:bg-white/10 hover:text-white',
        )
      }
    >
      <Icon className="size-[18px] shrink-0" />
      {label}
    </NavLink>
  )
}

function Brand() {
  return (
    <div className="flex items-center gap-2.5">
      <Mark />
      <div className="leading-tight">
        <div className="font-display text-[15px] font-bold tracking-tight text-white">Document AI</div>
        <div className="text-[12px] text-white/60">Assistant</div>
      </div>
    </div>
  )
}

/** Old URLs keep working: /ask?q=… → /?q=…, /status → /system. */
function Redirect({ to }: { to: string }) {
  const { search } = useLocation()
  return <Navigate to={`${to}${search}`} replace />
}

export default function App() {
  return (
    <div className="flex min-h-full flex-col lg:flex-row">
      {/* ---- sidebar (desktop) ---- */}
      {/* The outer column carries the colour down the whole page; the inner panel sticks. */}
      <div className="hidden w-64 shrink-0 bg-brand lg:block">
      <aside className="sticky top-0 flex h-screen flex-col px-4 py-5">
        <Brand />
        <nav className="mt-8 flex flex-col gap-1">
          {NAV.map((n) => (
            <NavItem key={n.to} {...n} />
          ))}
        </nav>
        <div className="mt-auto border-t border-white/15 pt-4">
          <p className="mb-2.5 text-[12px] font-medium text-white/50">Status</p>
          <SidebarStatus />
        </div>
      </aside>
      </div>

      {/* ---- top bar (tablet / phone) ---- */}
      <header className="sticky top-0 z-20 bg-brand px-4 pt-3 pb-2 lg:hidden">
        <Brand />
        <nav className="scrollbar-thin -mx-4 mt-3 flex gap-1 overflow-x-auto px-4 pb-1">
          {NAV.map((n) => (
            <NavItem key={n.to} {...n} compact />
          ))}
        </nav>
      </header>

      <main className="min-w-0 flex-1">
        <div className="mx-auto w-full max-w-[1240px] px-4 py-8 sm:px-8 lg:px-10 lg:py-10">
          <Routes>
            <Route path="/" element={<AskPage />} />
            <Route path="/documents" element={<DocumentsPage />} />
            <Route path="/documents/:docId" element={<InspectorPage />} />
            <Route path="/search" element={<SearchPage />} />
            <Route path="/privacy" element={<PrivacyPage />} />
            <Route path="/system" element={<StatusPage />} />
            <Route path="/ask" element={<Redirect to="/" />} />
            <Route path="/status" element={<Redirect to="/system" />} />
          </Routes>
        </div>
      </main>
    </div>
  )
}
