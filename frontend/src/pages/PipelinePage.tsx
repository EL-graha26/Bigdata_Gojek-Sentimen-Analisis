import { useMemo, useState } from 'react'
import {
  ArrowRight,
  Award,
  CheckCircle2,
  Cpu,
  Database,
  Filter,
  GitBranch,
  Sparkles,
} from 'lucide-react'
import type { SentimentLabel, SummaryData } from '../types'

interface PipelinePageProps {
  data: SummaryData
}

const LABELS: SentimentLabel[] = ['Positif', 'Netral', 'Negatif']

const PIPELINE_STEPS = [
  {
    step: '01',
    title: 'Docker HDFS',
    metric: '448.600 ulasan',
    detail: 'Penyimpanan terdistribusi dataset mentah Parquet di NameNode/DataNode.',
    icon: Database,
    iconStyle: 'bg-slate-100 text-slate-700',
  },
  {
    step: '02',
    title: 'PySpark Cleaning',
    metric: '441.511 bersih',
    detail: 'Regex cleaning, deduplikasi, serta pelabelan sentimen dari rating.',
    icon: Filter,
    iconStyle: 'bg-emerald-50 text-[#00AA13]',
  },
  {
    step: '03',
    title: 'TF-IDF 10k',
    metric: '10.000 fitur',
    detail: 'Tokenisasi kata, stopword removal, HashingTF (10k), dan pembobotan IDF.',
    icon: Sparkles,
    iconStyle: 'bg-amber-50 text-amber-600',
  },
  {
    step: '04',
    title: 'Logistic Regression',
    metric: 'Akurasi 87,29%',
    detail: 'GridSearch CV 9 kombinasi dengan pemenang L2 Ridge (regParam=0.01).',
    icon: Cpu,
    iconStyle: 'bg-emerald-50 text-[#00AA13]',
  },
]

function formatInt(value: number) {
  return value.toLocaleString('id-ID')
}

function formatPct(value: number) {
  return `${value.toFixed(2).replace('.', ',')}%`
}

// hitung warna latar sel confusion matrix mode terang
function getCellStyle(value: number, maxVal: number, isDiagonal: boolean) {
  const ratio = maxVal > 0 ? Math.sqrt(value / maxVal) : 0
  if (isDiagonal) {
    const alpha = 0.12 + ratio * 0.34
    return {
      backgroundColor: `rgba(92, 157, 108, ${alpha.toFixed(2)})`,
      borderColor: 'rgba(130, 194, 145, 0.34)',
    }
  }
  const alpha = 0.05 + ratio * 0.15
  return {
    backgroundColor: `rgba(130, 145, 134, ${alpha.toFixed(2)})`,
    borderColor: '#303a34',
  }
}

export function PipelinePage({ data }: PipelinePageProps) {
  const [selectedCell, setSelectedCell] = useState<{
    actual: SentimentLabel
    predicted: SentimentLabel
    count: number
    rowTotal: number
  } | null>(null)

  const maxMatrixValue = useMemo(() => {
    let highest = 0
    for (const row of data.confusion_matrix) {
      for (const pred of LABELS) {
        if (row[pred] > highest) highest = row[pred]
      }
    }
    return highest
  }, [data.confusion_matrix])

  return (
    <div className="space-y-6">
      {/* alur 4 tahap pemrosesan big data */}
      <section className="clean-card rounded-2xl p-6">
        <div className="mb-5 flex flex-col justify-between gap-2 sm:flex-row sm:items-center">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-50 text-[#00AA13]">
              <GitBranch className="h-4 w-4" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-slate-900">
                Evaluasi & Pipeline Big Data
              </h1>
              <p className="text-xs text-slate-500">
                Alur pemrosesan 4 tahap dari penyimpanan HDFS hingga pelatihan
                model PySpark MLlib
              </p>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-4">
          {PIPELINE_STEPS.map((item, idx) => {
            const Icon = item.icon
            const isLast = idx === PIPELINE_STEPS.length - 1

            return (
              <div key={item.step} className="relative flex items-stretch">
                <div className="flex w-full flex-col justify-between rounded-xl border border-slate-200 bg-slate-50/70 p-4">
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <div
                        className={`flex h-9 w-9 items-center justify-center rounded-lg ${item.iconStyle}`}
                      >
                        <Icon className="h-4 w-4" strokeWidth={2.1} />
                      </div>
                      <span className="rounded-md border border-slate-200 bg-white px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-600">
                        Tahap {item.step}
                      </span>
                    </div>

                    <h2 className="mt-3 text-sm font-bold text-slate-900">
                      {item.title}
                    </h2>
                    <p className="mt-1 text-xs leading-relaxed text-slate-600">
                      {item.detail}
                    </p>
                  </div>

                  <div className="mt-4 border-t border-slate-200 pt-2.5">
                    <span className="text-xs font-semibold text-[#00AA13]">
                      {item.metric}
                    </span>
                  </div>
                </div>

                {!isLast && (
                  <div className="pointer-events-none -right-3.5 top-1/2 z-10 hidden -translate-y-1/2 lg:absolute lg:flex">
                    <div className="flex h-7 w-7 items-center justify-center rounded-full border border-slate-200 bg-white text-slate-500 shadow-sm">
                      <ArrowRight className="h-3.5 w-3.5" />
                    </div>
                  </div>
                )}
              </div>
            )
          })}
        </div>
      </section>

      {/* confusion matrix 3x3 & tabel gridsearch */}
      <section className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="clean-card flex flex-col justify-between rounded-2xl p-6 xl:col-span-6">
          <div>
            <div className="mb-4">
              <h2 className="text-base font-semibold text-slate-900">
                Confusion Matrix 3x3 (Data Uji 20%)
              </h2>
              <p className="text-xs text-slate-500">
                Klik atau arahkan kursor ke sel untuk melihat rincian prediksi
              </p>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full border-separate border-spacing-2 text-center">
                <thead>
                  <tr>
                    <th className="p-2 text-left text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                      Aktual \ Prediksi
                    </th>
                    {LABELS.map((label) => (
                      <th
                        key={label}
                        className="p-2 text-xs font-semibold text-slate-700"
                      >
                        {label}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {data.confusion_matrix.map((row) => {
                    const rowTotal = LABELS.reduce(
                      (sum, label) => sum + Number(row[label] ?? 0),
                      0,
                    )
                    return (
                      <tr key={row.actual}>
                        <th className="p-2 text-left text-xs font-semibold text-slate-700">
                          {row.actual}
                        </th>
                        {LABELS.map((pred) => {
                          const count = Number(row[pred] ?? 0)
                          const isDiagonal = row.actual === pred
                          const isSelected =
                            selectedCell?.actual === row.actual &&
                            selectedCell?.predicted === pred
                          const pct = rowTotal > 0 ? (count / rowTotal) * 100 : 0

                          return (
                            <td key={pred}>
                              <button
                                type="button"
                                onMouseEnter={() =>
                                  setSelectedCell({
                                    actual: row.actual,
                                    predicted: pred,
                                    count,
                                    rowTotal,
                                  })
                                }
                                onClick={() =>
                                  setSelectedCell({
                                    actual: row.actual,
                                    predicted: pred,
                                    count,
                                    rowTotal,
                                  })
                                }
                                    style={getCellStyle(
                                  count,
                                  maxMatrixValue,
                                  isDiagonal,
                                )}
                                className={`w-full rounded-xl border px-3 py-3.5 transition-colors ${
                                  isSelected
                                    ? 'ring-2 ring-[#00AA13]'
                                    : 'hover:border-slate-400'
                                }`}
                              >
                                <span className="block text-sm font-bold text-slate-900 tabular-nums">
                                  {formatInt(count)}
                                </span>
                                <span className="mt-0.5 block text-[11px] font-medium text-slate-600 tabular-nums">
                                  {formatPct(pct)}
                                </span>
                              </button>
                            </td>
                          )
                        })}
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="mt-4 flex items-center gap-2.5 rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-xs text-slate-700">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-[#00AA13]" />
            {selectedCell ? (
              <p>
                Aktual <strong>{selectedCell.actual}</strong> diprediksi{' '}
                <strong>{selectedCell.predicted}</strong>:{' '}
                <strong className="text-[#00AA13]">
                  {formatInt(selectedCell.count)}
                </strong>{' '}
                dari {formatInt(selectedCell.rowTotal)} ulasan (
                {formatPct(
                  selectedCell.rowTotal > 0
                    ? (selectedCell.count / selectedCell.rowTotal) * 100
                    : 0,
                )}
                ).
              </p>
            ) : (
              <p>
                Total prediksi tepat pada diagonal utama:{' '}
                <strong className="text-slate-900">77.114 ulasan</strong> dari
                88.347 data uji (87,29%).
              </p>
            )}
          </div>
        </div>

        <div className="clean-card flex flex-col justify-between gap-5 rounded-2xl p-6 xl:col-span-6">
          <div>
            <div className="mb-4 flex items-center justify-between gap-2">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Hasil GridSearch 9 Kombinasi Model
                </h2>
                <p className="text-xs text-slate-500">
                  3-Fold Cross Validation untuk Logistic Regression
                </p>
              </div>
              <span className="inline-flex items-center gap-1.5 rounded-md border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-[11px] font-semibold text-emerald-700">
                <Award className="h-3.5 w-3.5" />
                L2 Ridge Terbaik
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3 font-semibold">Rank</th>
                    <th className="py-2 pr-3 font-semibold">regParam</th>
                    <th className="py-2 pr-3 font-semibold">elasticNetParam</th>
                    <th className="py-2 pr-3 font-semibold">Jenis</th>
                    <th className="py-2 text-right font-semibold">Akurasi CV</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {data.gridsearch.map((row) => {
                    const isWinner = row.rank === 1
                    const regType =
                      row.elasticNetParam === 0
                        ? 'L2 (Ridge)'
                        : row.elasticNetParam === 1
                          ? 'L1 (Lasso)'
                          : 'ElasticNet'

                    return (
                      <tr
                        key={row.rank}
                        className={
                          isWinner
                            ? 'bg-emerald-50/80 font-medium text-slate-900'
                            : 'text-slate-600 hover:bg-slate-50'
                        }
                      >
                        <td className="py-2 pr-3">
                          {isWinner ? (
                            <span className="inline-flex rounded bg-[#00AA13] px-2 py-0.5 text-[11px] font-bold text-white">
                              #1
                            </span>
                          ) : (
                            `#${row.rank}`
                          )}
                        </td>
                        <td className="py-2 pr-3 font-mono">{row.regParam}</td>
                        <td className="py-2 pr-3 font-mono">
                          {row.elasticNetParam}
                        </td>
                        <td className="py-2 pr-3">
                          {regType}
                          {isWinner && (
                            <span className="ml-1.5 text-[11px] font-semibold text-[#00AA13]">
                              (Terbaik)
                            </span>
                          )}
                        </td>
                        <td className="py-2 text-right font-semibold text-slate-900 tabular-nums">
                          {formatPct(row.accuracy * 100)}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* metrik presisi, recall, dan f1-score per kelas */}
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
            <h3 className="mb-2.5 text-xs font-semibold text-slate-800">
              Metrik Evaluasi per Kelas Sentimen
            </h3>
            <div className="grid grid-cols-3 gap-2.5 text-xs">
              {data.evaluasi_kelas.map((item) => (
                <div
                  key={item.Sentimen}
                  className="rounded-lg border border-slate-200 bg-white p-2.5"
                >
                  <p className="font-semibold text-slate-900">
                    {item.Sentimen}
                  </p>
                  <p className="mt-1 text-[11px] text-slate-500">
                    Precision:{' '}
                    <strong className="text-slate-800">
                      {formatPct(item.Precision * 100)}
                    </strong>
                  </p>
                  <p className="text-[11px] text-slate-500">
                    Recall:{' '}
                    <strong className="text-slate-800">
                      {formatPct(item.Recall * 100)}
                    </strong>
                  </p>
                  <p className="text-[11px] text-slate-500">
                    F1:{' '}
                    <strong className="text-slate-800">
                      {formatPct(item['F1-Score'] * 100)}
                    </strong>
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>
    </div>
  )
}
