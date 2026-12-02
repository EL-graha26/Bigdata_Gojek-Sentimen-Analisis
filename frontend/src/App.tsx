import { useEffect, useState } from 'react'
import { Sidebar } from './components/Sidebar'
import { FALLBACK_SUMMARY } from './data/fallbackSummary'
import { ExplorerPage } from './pages/ExplorerPage'
import { OverviewPage } from './pages/OverviewPage'
import { PipelinePage } from './pages/PipelinePage'
import type { HealthStatus, PageId, SummaryData } from './types'

const API_BASE = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

export function App() {
  const [activePage, setActivePage] = useState<PageId>('overview')
  const [summary, setSummary] = useState<SummaryData>(FALLBACK_SUMMARY)
  const [isBackendOnline, setIsBackendOnline] = useState(false)
  const [hdfsAvailable, setHdfsAvailable] = useState(false)

  useEffect(() => {
    let cancelled = false

    async function loadSummary() {
      try {
        const [summaryRes, healthRes] = await Promise.all([
          fetch(`${API_BASE}/api/summary`),
          fetch(`${API_BASE}/api/health`).catch(() => null),
        ])

        if (!cancelled && summaryRes.ok) {
          const payload = (await summaryRes.json()) as SummaryData
          setSummary(payload)
          setIsBackendOnline(true)
        }

        if (!cancelled && healthRes && healthRes.ok) {
          const health = (await healthRes.json()) as HealthStatus
          setHdfsAvailable(Boolean(health.hdfs_available))
        }
      } catch {
        // pakai data aktual proyek saat backend offline
        if (!cancelled) {
          setIsBackendOnline(false)
          setHdfsAvailable(false)
        }
      }
    }

    loadSummary()
    return () => {
      cancelled = true
    }
  }, [])

  return (
    <div className="min-h-screen bg-slate-50 p-4 text-slate-900 lg:p-8">
      <div className="mx-auto flex max-w-[1600px] flex-col gap-5 lg:flex-row lg:items-start">
        <Sidebar
          activePage={activePage}
          onSelectPage={setActivePage}
          isBackendOnline={isBackendOnline}
          hdfsAvailable={hdfsAvailable}
        />

        <main className="min-w-0 flex-1">
          {activePage === 'overview' && (
            <OverviewPage
              data={summary}
              isBackendOnline={isBackendOnline}
              hdfsAvailable={hdfsAvailable}
            />
          )}
          {activePage === 'pipeline' && <PipelinePage data={summary} />}
          {activePage === 'explorer' && (
            <ExplorerPage apiBase={API_BASE} samples={summary.sampel} />
          )}
        </main>
      </div>
    </div>
  )
}

export default App
