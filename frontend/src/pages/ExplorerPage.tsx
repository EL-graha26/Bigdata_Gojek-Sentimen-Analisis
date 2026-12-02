import { useMemo, useState, type FormEvent } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  LoaderCircle,
  Search,
  Send,
  XCircle,
} from 'lucide-react'
import type { PredictionResult, SampleRow, SentimentLabel } from '../types'

interface ExplorerPageProps {
  apiBase: string
  samples: SampleRow[]
}

type SampleFilter = 'all' | 'correct' | 'wrong'

const SAMPLE_PROMPTS = [
  'Driver ramah sekali dan pesanan makanan sampai lebih cepat dari perkiraan!',
  'Aplikasi sering error saat mau bayar pakai GoPay, saldo terpotong tapi gagal.',
  'Lumayan membantu, tapi tarif pas jam sibuk agak tinggi.',
]

const BADGE_STYLES: Record<SentimentLabel, string> = {
  Positif: 'border-emerald-200 bg-emerald-50 text-emerald-700',
  Netral: 'border-amber-200 bg-amber-50 text-amber-700',
  Negatif: 'border-red-200 bg-red-50 text-red-700',
}

const BAR_STYLES: Record<SentimentLabel, string> = {
  Positif: 'bg-[#00AA13]',
  Netral: 'bg-amber-500',
  Negatif: 'bg-red-500',
}

const ROWS_PER_PAGE = 10

export function ExplorerPage({ apiBase, samples }: ExplorerPageProps) {
  const [reviewText, setReviewText] = useState(SAMPLE_PROMPTS[0])
  const [isPredicting, setIsPredicting] = useState(false)
  const [predictError, setPredictError] = useState<string | null>(null)
  const [prediction, setPrediction] = useState<PredictionResult | null>(null)

  const [query, setQuery] = useState('')
  const [filterMode, setFilterMode] = useState<SampleFilter>('all')
  const [page, setPage] = useState(1)

  async function handlePredict(event: FormEvent) {
    event.preventDefault()
    const trimmed = reviewText.trim()
    if (!trimmed) {
      setPredictError('Masukkan teks ulasan terlebih dahulu.')
      return
    }

    setIsPredicting(true)
    setPredictError(null)
    try {
      const res = await fetch(`${apiBase}/api/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: trimmed }),
      })

      if (!res.ok) {
        const errBody: unknown = await res.json().catch(() => null)
        const detail =
          errBody && typeof errBody === 'object' && 'detail' in errBody
            ? String(errBody.detail)
            : `Server mengembalikan status ${res.status}`
        throw new Error(detail)
      }

      const payload = (await res.json()) as PredictionResult
      setPrediction(payload)
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : 'Gagal terhubung ke backend FastAPI di http://localhost:8000'
      setPredictError(
        message.includes('Failed to fetch')
          ? 'Backend FastAPI di http://localhost:8000 sedang offline. Jalankan server FastAPI dan HDFS model untuk melakukan inferensi langsung.'
          : message,
      )
    } finally {
      setIsPredicting(false)
    }
  }

  const filteredSamples = useMemo(() => {
    const q = query.trim().toLowerCase()
    return samples.filter((row) => {
      if (filterMode === 'correct' && !row.is_correct) return false
      if (filterMode === 'wrong' && row.is_correct) return false
      if (!q) return true
      return (
        row.text.toLowerCase().includes(q) ||
        row.actual_label.toLowerCase().includes(q) ||
        row.pred_label.toLowerCase().includes(q)
      )
    })
  }, [samples, query, filterMode])

  const totalPages = Math.max(
    1,
    Math.ceil(filteredSamples.length / ROWS_PER_PAGE),
  )
  const safePage = Math.min(page, totalPages)
  const paginatedSamples = useMemo(() => {
    const start = (safePage - 1) * ROWS_PER_PAGE
    return filteredSamples.slice(start, start + ROWS_PER_PAGE)
  }, [filteredSamples, safePage])

  function handleFilterChange(next: SampleFilter) {
    setFilterMode(next)
    setPage(1)
  }

  function handleSearchChange(value: string) {
    setQuery(value)
    setPage(1)
  }

  return (
    <div className="space-y-6">
      {/* form uji prediksi real-time ke endpoint fastapi */}
      <section className="clean-card rounded-2xl p-6">
        <div className="mb-4">
          <h1 className="text-lg font-bold tracking-tight text-slate-900">
            Uji Model HDFS & Eksplorasi Ulasan
          </h1>
          <p className="mt-1 text-xs text-slate-500">
            Uji kalimat ulasan secara langsung menggunakan model PySpark MLlib
            melalui{' '}
            <code className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-[11px] text-slate-700">
              POST /api/predict
            </code>
            .
          </p>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <form onSubmit={handlePredict} className="space-y-3 lg:col-span-7">
            <textarea
              rows={4}
              value={reviewText}
              onChange={(e) => setReviewText(e.target.value)}
              placeholder="Tulis ulasan pengguna Gojek di sini..."
              className="w-full rounded-xl border border-slate-200 bg-white p-3.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#00AA13] focus:outline-none"
            />

            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs text-slate-500">Contoh cepat:</span>
              {SAMPLE_PROMPTS.map((sample, index) => (
                <button
                  key={sample}
                  type="button"
                  onClick={() => setReviewText(sample)}
                  className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100"
                >
                  Contoh #{index + 1}
                </button>
              ))}
            </div>

            <div className="pt-1">
              <button
                type="submit"
                disabled={isPredicting}
                className="inline-flex items-center gap-2 rounded-xl bg-[#00AA13] px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-[#009410] disabled:cursor-not-allowed disabled:opacity-60"
              >
                {isPredicting ? (
                  <LoaderCircle className="h-4 w-4 animate-spin" />
                ) : (
                  <Send className="h-4 w-4" />
                )}
                {isPredicting ? 'Memproses...' : 'Prediksi Sentimen'}
              </button>
            </div>
          </form>

          <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-slate-50 p-5 lg:col-span-5">
            {predictError ? (
              <div className="flex items-start gap-2.5 rounded-lg border border-red-200 bg-red-50 p-3.5 text-xs text-red-700">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
                <p className="leading-relaxed">{predictError}</p>
              </div>
            ) : prediction ? (
              <div className="space-y-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-slate-500">
                    Hasil Prediksi Model
                  </span>
                  <span
                    className={`rounded-md border px-3 py-1 text-xs font-bold ${
                      BADGE_STYLES[prediction.sentiment] ?? BADGE_STYLES.Netral
                    }`}
                  >
                    {prediction.sentiment}
                  </span>
                </div>

                <div className="space-y-3">
                  {(['Positif', 'Netral', 'Negatif'] as SentimentLabel[]).map(
                    (label) => {
                      const pct = prediction.probabilities[label] ?? 0
                      return (
                        <div key={label} className="space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-medium text-slate-700">
                              {label}
                            </span>
                            <span className="font-mono font-semibold text-slate-900">
                              {pct.toFixed(2)}%
                            </span>
                          </div>
                          <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
                            <div
                              className={`h-full rounded-full transition-all duration-300 ${BAR_STYLES[label]}`}
                              style={{
                                width: `${Math.min(100, Math.max(0, pct))}%`,
                              }}
                            />
                          </div>
                        </div>
                      )
                    },
                  )}
                </div>
              </div>
            ) : (
              <div className="flex h-full flex-col items-center justify-center py-6 text-center">
                <p className="text-sm font-semibold text-slate-800">
                  Belum Ada Prediksi
                </p>
                <p className="mt-1 max-w-xs text-xs text-slate-500">
                  Masukkan teks ulasan lalu klik Prediksi Sentimen untuk melihat
                  kelas serta skor probabilitasnya.
                </p>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* tabel eksplorasi sampel ulasan hdfs */}
      <section className="clean-card rounded-2xl p-6">
        <div className="mb-5 flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Sampel Ulasan HDFS
            </h2>
            <p className="text-xs text-slate-500">
              Menampilkan {filteredSamples.length} ulasan terfilter dari{' '}
              {samples.length} sampel data uji
            </p>
          </div>

          <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
            <div className="relative">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
              <input
                type="search"
                value={query}
                onChange={(e) => handleSearchChange(e.target.value)}
                placeholder="Cari teks atau label..."
                className="w-full rounded-xl border border-slate-200 bg-white py-2 pl-9 pr-3 text-xs text-slate-900 placeholder:text-slate-400 focus:border-[#00AA13] focus:outline-none sm:w-60"
              />
            </div>

            <div className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-slate-50 p-1">
              {(
                [
                  { id: 'all', label: 'Semua' },
                  { id: 'correct', label: 'Prediksi Tepat' },
                  { id: 'wrong', label: 'Salah Prediksi' },
                ] as const
              ).map((item) => {
                const active = filterMode === item.id
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleFilterChange(item.id)}
                    className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                      active
                        ? 'bg-white text-slate-900 shadow-sm'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {item.label}
                  </button>
                )
              })}
            </div>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2.5 pr-4 font-semibold">Ulasan Pengguna</th>
                <th className="w-28 py-2.5 pr-4 font-semibold">Aktual</th>
                <th className="w-28 py-2.5 pr-4 font-semibold">Prediksi</th>
                <th className="w-28 py-2.5 text-right font-semibold">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {paginatedSamples.length === 0 ? (
                <tr>
                  <td
                    colSpan={4}
                    className="py-8 text-center text-sm text-slate-500"
                  >
                    Tidak ada ulasan yang cocok dengan pencarian atau filter.
                  </td>
                </tr>
              ) : (
                paginatedSamples.map((row, idx) => (
                  <tr
                    key={`${safePage}-${idx}-${row.text.slice(0, 18)}`}
                    className="hover:bg-slate-50"
                  >
                    <td className="py-3 pr-4 leading-relaxed text-slate-800">
                      {row.text}
                    </td>
                    <td className="py-3 pr-4">
                      <span
                        className={`inline-flex rounded-md border px-2.5 py-0.5 text-[11px] font-semibold ${
                          BADGE_STYLES[row.actual_label] ?? BADGE_STYLES.Netral
                        }`}
                      >
                        {row.actual_label}
                      </span>
                    </td>
                    <td className="py-3 pr-4">
                      <span
                        className={`inline-flex rounded-md border px-2.5 py-0.5 text-[11px] font-semibold ${
                          BADGE_STYLES[row.pred_label] ?? BADGE_STYLES.Netral
                        }`}
                      >
                        {row.pred_label}
                      </span>
                    </td>
                    <td className="py-3 text-right">
                      {row.is_correct ? (
                        <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-[#00AA13]">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          Tepat
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-red-600">
                          <XCircle className="h-3.5 w-3.5" />
                          Salah
                        </span>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* pagination 10 baris per halaman */}
        <div className="mt-4 flex items-center justify-between border-t border-slate-200 pt-4 text-xs text-slate-500">
          <span>
            Halaman <strong className="text-slate-900">{safePage}</strong> dari{' '}
            <strong className="text-slate-900">{totalPages}</strong>
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={safePage <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-medium text-slate-700 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              Prev
            </button>
            <button
              type="button"
              disabled={safePage >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-medium text-slate-700 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Next
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </section>
    </div>
  )
}
