import { BarChart3, GitMerge, MessageSquareText, Server } from 'lucide-react'
import type { PageId } from '../types'

interface SidebarProps {
  activePage: PageId
  onSelectPage: (page: PageId) => void
  isBackendOnline: boolean
  hdfsAvailable: boolean
}

const NAV_ITEMS: Array<{
  id: PageId
  label: string
  caption: string
  icon: typeof BarChart3
}> = [
  {
    id: 'overview',
    label: 'Overview',
    caption: 'Ringkasan & sentimen',
    icon: BarChart3,
  },
  {
    id: 'pipeline',
    label: 'Evaluasi & Pipeline',
    caption: 'Matriks, CV & Big Data',
    icon: GitMerge,
  },
  {
    id: 'explorer',
    label: 'Uji & Eksplorasi',
    caption: 'Prediksi live & sampel',
    icon: MessageSquareText,
  },
]

// sidebar kiri bersih mode terang dengan navigasi 3 halaman utama
export function Sidebar({
  activePage,
  onSelectPage,
  isBackendOnline,
  hdfsAvailable,
}: SidebarProps) {
  const statusLabel = isBackendOnline
    ? hdfsAvailable
      ? 'HDFS Cluster Aktif'
      : 'FastAPI Aktif (CSV)'
    : 'Mode Data Lokal'

  const statusBadgeClass = isBackendOnline
    ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
    : 'bg-slate-100 text-slate-700 border-slate-200'

  return (
    <aside className="clean-card flex w-full shrink-0 flex-col justify-between rounded-2xl p-4 lg:sticky lg:top-6 lg:h-[calc(100vh-3rem)] lg:w-[240px]">
      <div className="space-y-6">
        <div className="flex items-center gap-3 border-b border-slate-100 px-1 pb-4">
          <div className="brand-mark flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-[#00AA13] text-white">
            <BarChart3 className="h-5 w-5" strokeWidth={2.2} />
          </div>
          <div className="min-w-0">
            <p className="truncate text-sm font-bold tracking-tight text-slate-900">
              Gojek <span className="text-[#00AA13]">Analytics</span>
            </p>
            <p className="truncate text-xs text-slate-500">
              Sentiment Dashboard
            </p>
          </div>
        </div>

        <nav
          className="grid grid-cols-3 gap-2 lg:grid-cols-1"
          aria-label="Navigasi utama"
        >
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            const isActive = activePage === item.id

            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectPage(item.id)}
                className={`flex items-center gap-3 rounded-xl border px-3 py-2.5 text-left transition-colors ${
                  isActive
                    ? 'border-emerald-200 bg-emerald-50 text-[#00AA13] shadow-sm'
                    : 'border-transparent text-slate-600 hover:bg-slate-50 hover:text-slate-900'
                }`}
              >
                <span
                  className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg ${
                    isActive
                      ? 'bg-[#00AA13] text-white'
                      : 'bg-slate-100 text-slate-500'
                  }`}
                >
                  <Icon className="h-4 w-4" strokeWidth={2} />
                </span>
                <span className="hidden min-w-0 lg:block">
                  <span className="block truncate text-xs font-semibold leading-tight">
                    {item.label}
                  </span>
                  <span
                    className={`mt-0.5 block truncate text-[11px] ${
                      isActive ? 'text-emerald-700/80' : 'text-slate-500'
                    }`}
                  >
                    {item.caption}
                  </span>
                </span>
              </button>
            )
          })}
        </nav>
      </div>

      <div className="mt-4 hidden rounded-xl border border-slate-200 bg-slate-50 p-3 lg:block">
        <div className="flex items-center gap-2 text-xs font-semibold text-slate-700">
          <Server className="h-3.5 w-3.5 text-slate-500" />
          <span>Status Sistem</span>
        </div>
        <div className="mt-2">
          <span
            className={`inline-flex rounded-md border px-2.5 py-1 text-[11px] font-semibold ${statusBadgeClass}`}
          >
            {statusLabel}
          </span>
        </div>
        <p className="mt-2 text-[11px] leading-relaxed text-slate-500">
          {isBackendOnline
            ? 'Terhubung ke FastAPI :8000'
            : 'Menampilkan data aktual proyek'}
        </p>
      </div>
    </aside>
  )
}
