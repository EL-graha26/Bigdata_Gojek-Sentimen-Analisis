import { useMemo, useState } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  Lightbulb,
  MinusCircle,
  Tag,
  ThumbsDown,
  ThumbsUp,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { KpiCard } from '../components/KpiCard'
import type { SentimentLabel, SummaryData } from '../types'

interface OverviewPageProps {
  data: SummaryData
  isBackendOnline: boolean
  hdfsAvailable: boolean
}

type KeywordFilter = 'Semua' | SentimentLabel

const SENTIMENT_COLORS: Record<SentimentLabel, string> = {
  Positif: '#6faf7e',
  Negatif: '#c17468',
  Netral: '#c0a466',
}

const VOLUME_DONUT = [
  { name: 'Positif' as SentimentLabel, value: 306187, pct: '69,35%' },
  { name: 'Negatif' as SentimentLabel, value: 117442, pct: '26,59%' },
  { name: 'Netral' as SentimentLabel, value: 17882, pct: '4,05%' },
]

const PILL_STYLES: Record<SentimentLabel, string> = {
  Positif: 'border-emerald-200 bg-emerald-50 text-emerald-800',
  Netral: 'border-amber-200 bg-amber-50 text-amber-800',
  Negatif: 'border-red-200 bg-red-50 text-red-800',
}

const SCORE_STYLES: Record<SentimentLabel, string> = {
  Positif: 'text-emerald-700 bg-white/80',
  Netral: 'text-amber-700 bg-white/80',
  Negatif: 'text-red-700 bg-white/80',
}

function formatInt(value: number) {
  return value.toLocaleString('id-ID')
}

function formatPct(value: number) {
  return `${value.toFixed(2).replace('.', ',')}%`
}

export function OverviewPage({
  data,
  isBackendOnline,
  hdfsAvailable,
}: OverviewPageProps) {
  const [keywordFilter, setKeywordFilter] = useState<KeywordFilter>('Semua')

  // hitung jumlah kata dan pilih top kata per kelas untuk tampilan pill
  const keywordSummary = useMemo(() => {
    const counts: Record<SentimentLabel, number> = {
      Positif: 0,
      Netral: 0,
      Negatif: 0,
    }
    const grouped: Record<SentimentLabel, typeof data.bobot_kata> = {
      Positif: [],
      Netral: [],
      Negatif: [],
    }

    for (const item of data.bobot_kata) {
      counts[item.sentiment] += 1
      grouped[item.sentiment].push(item)
    }

    const limitPerClass = keywordFilter === 'Semua' ? 8 : 18
    const classes: SentimentLabel[] =
      keywordFilter === 'Semua'
        ? ['Positif', 'Netral', 'Negatif']
        : [keywordFilter]

    const items = classes.flatMap((sentiment) =>
      [...grouped[sentiment]]
        .sort((a, b) => b.coefficient - a.coefficient)
        .slice(0, limitPerClass),
    )

    return { counts, items }
  }, [data.bobot_kata, keywordFilter])

  const neutralMetric = useMemo(
    () => data.evaluasi_kelas.find((item) => item.Sentimen === 'Netral'),
    [data.evaluasi_kelas],
  )

  return (
    <div className="space-y-6">
      {/* header ringkas halaman utama */}
      <header className="clean-card overview-hero flex flex-col justify-between gap-5 rounded-2xl px-6 py-6 sm:flex-row sm:items-center lg:px-8">
        <div>
          <p className="mb-2 flex items-center gap-2 text-xs font-medium text-emerald-700">
            <span className="h-1.5 w-1.5 rounded-full bg-[#00AA13]" />
            Analitik ulasan aplikasi
          </p>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 sm:text-[28px]">
            Dasbor Sentimen Ulasan Gojek
          </h1>
          <p className="mt-2 max-w-2xl text-sm leading-relaxed text-slate-500">
            Volume, pola sentimen, dan evaluasi model dari ulasan pengguna
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700">
            Docker Hadoop + PySpark MLlib
          </span>
          <span
            className={`rounded-lg border px-3 py-1.5 text-xs font-semibold ${
              isBackendOnline && hdfsAvailable
                ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
                : 'border-slate-200 bg-slate-100 text-slate-700'
            }`}
          >
            {isBackendOnline && hdfsAvailable
              ? 'HDFS Cluster Aktif'
              : isBackendOnline
                ? 'FastAPI Aktif'
                : 'Data Aktual Proyek'}
          </span>
        </div>
      </header>

      {/* baris 1: 4 kartu kpi volume ulasan & sentimen */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard
          title="Total Ulasan Diproses"
          value={formatInt(data.kpi.clean_rows)}
          badgeText="98,42% bersih"
          subtitle={`dari ${formatInt(data.kpi.raw_rows)} data mentah HDFS`}
          icon={Database}
          tone="slate"
        />
        <KpiCard
          title="Ulasan Positif"
          value="306.187"
          badgeText="69,35%"
          subtitle="Dominasi ulasan kepuasan"
          icon={ThumbsUp}
          tone="emerald"
        />
        <KpiCard
          title="Ulasan Negatif"
          value="117.442"
          badgeText="26,59%"
          subtitle="Keluhan aplikasi & layanan"
          icon={ThumbsDown}
          tone="red"
        />
        <KpiCard
          title="Ulasan Netral"
          value="17.882"
          badgeText="4,05%"
          subtitle="Ulasan bintang 3 / campuran"
          icon={MinusCircle}
          tone="amber"
        />
      </section>

      {/* baris 2: 2 kolom grafik utama */}
      <section className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="clean-card rounded-2xl p-6 xl:col-span-5">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-slate-900">
              Distribusi Sentimen Pengguna
            </h2>
            <p className="text-xs text-slate-500">
              Proporsi {formatInt(data.kpi.clean_rows)} ulasan bersih berdasarkan
              kategori sentimen
            </p>
          </div>

          <div className="h-[230px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={VOLUME_DONUT}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={62}
                  outerRadius={90}
                  paddingAngle={2}
                  stroke="#171e1a"
                  strokeWidth={2}
                >
                  {VOLUME_DONUT.map((entry) => (
                    <Cell
                      key={entry.name}
                      fill={SENTIMENT_COLORS[entry.name]}
                    />
                  ))}
                </Pie>
                <Tooltip
                  formatter={(value) => [
                    `${formatInt(Number(value ?? 0))} ulasan`,
                    'Volume',
                  ]}
                  contentStyle={{
            backgroundColor: '#202923',
            borderColor: '#39443e',
                    borderRadius: '10px',
            color: '#e8eee9',
                    fontSize: '12px',
                    boxShadow: '0 4px 12px rgba(15, 23, 42, 0.08)',
                  }}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-3 grid grid-cols-3 gap-2.5">
            {VOLUME_DONUT.map((item) => (
              <div
                key={item.name}
                className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2.5 text-center"
              >
                <div className="flex items-center justify-center gap-1.5">
                  <span
                    className="h-2.5 w-2.5 rounded-full"
                    style={{ backgroundColor: SENTIMENT_COLORS[item.name] }}
                  />
                  <span className="text-xs font-medium text-slate-600">
                    {item.name}
                  </span>
                </div>
                <p className="mt-1 text-sm font-bold text-slate-900 tabular-nums">
                  {item.pct}
                </p>
                <p className="text-[11px] text-slate-500 tabular-nums">
                  {formatInt(item.value)}
                </p>
              </div>
            ))}
          </div>
        </div>

        <div className="clean-card flex flex-col justify-between rounded-2xl p-6 xl:col-span-7">
          <div className="mb-4 flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Perbandingan Aktual vs Prediksi & Metrik Model
              </h2>
              <p className="text-xs text-slate-500">
                Evaluasi pada 20% data uji (88.347 ulasan) dengan Logistic
                Regression
              </p>
            </div>

            <div className="flex items-center gap-2">
              <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-1.5 text-right">
                <span className="block text-[10px] font-medium uppercase tracking-wide text-emerald-700">
                  Akurasi Model
                </span>
                <span className="text-sm font-bold text-emerald-800 tabular-nums">
                  {formatPct(data.kpi.accuracy)}
                </span>
              </div>
              <div className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 text-right">
                <span className="block text-[10px] font-medium uppercase tracking-wide text-slate-500">
                  Weighted F1
                </span>
                <span className="text-sm font-bold text-slate-900 tabular-nums">
                  {formatPct(data.kpi.f1_score)}
                </span>
              </div>
            </div>
          </div>

          <div className="h-[280px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={data.distribusi}
                margin={{ top: 8, right: 12, left: 4, bottom: 4 }}
                barGap={8}
              >
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="#303a34"
                  vertical={false}
                />
                <XAxis
                  dataKey="Sentimen"
                  tick={{ fill: '#bac6bd', fontSize: 12, fontWeight: 500 }}
                  axisLine={{ stroke: '#39443e' }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: '#87958b', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                  tickFormatter={(v) => formatInt(Number(v))}
                />
                <Tooltip
                  formatter={(value, name) => [
                    `${formatInt(Number(value ?? 0))} ulasan`,
                    String(name ?? ''),
                  ]}
                  cursor={{ fill: '#26312a' }}
                  contentStyle={{
                    backgroundColor: '#202923',
                    borderColor: '#39443e',
                    borderRadius: '10px',
                    color: '#e8eee9',
                    fontSize: '12px',
                    boxShadow: '0 4px 12px rgba(15, 23, 42, 0.08)',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '8px' }} />
                <Bar
                  dataKey="Aktual (Data Uji)"
                  fill="#6faf7e"
                  radius={[6, 6, 0, 0]}
                  maxBarSize={44}
                />
                <Bar
                  dataKey="Prediksi Model"
                  fill="#526158"
                  radius={[6, 6, 0, 0]}
                  maxBarSize={44}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* baris 3: 2 kolom wawasan & kata kunci dominan */}
      <section className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="clean-card rounded-2xl p-6 xl:col-span-7">
          <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-100 text-slate-700">
                <Tag className="h-4 w-4" />
              </div>
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Kata Kunci Dominan per Sentimen
                </h2>
                <p className="text-xs text-slate-500">
                  Bobot koefisien Logistic Regression tertinggi dari tabel fitur
                </p>
              </div>
            </div>

            <div
              className="inline-flex flex-wrap items-center gap-1 rounded-xl border border-slate-200 bg-slate-50 p-1"
              role="tablist"
              aria-label="Filter kategori kata kunci"
            >
              {(
                ['Semua', 'Positif', 'Netral', 'Negatif'] as KeywordFilter[]
              ).map((tab) => {
                const active = keywordFilter === tab
                return (
                  <button
                    key={tab}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setKeywordFilter(tab)}
                    className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition-colors ${
                      active
                        ? 'bg-white text-slate-900 shadow-sm'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {tab}
                  </button>
                )
              })}
            </div>
          </div>

          {/* ringkasan keterangan warna & jumlah kata per kelas */}
          <div className="mt-4 flex flex-wrap items-center gap-2 text-xs">
            <span className="inline-flex items-center gap-1.5 rounded-md border border-emerald-200 bg-emerald-50 px-2.5 py-1 font-medium text-emerald-700">
              <span className="h-2 w-2 rounded-full bg-[#00AA13]" />
              Positif ({keywordSummary.counts.Positif} kata)
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-md border border-amber-200 bg-amber-50 px-2.5 py-1 font-medium text-amber-700">
              <span className="h-2 w-2 rounded-full bg-amber-500" />
              Netral ({keywordSummary.counts.Netral} kata)
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-md border border-red-200 bg-red-50 px-2.5 py-1 font-medium text-red-700">
              <span className="h-2 w-2 rounded-full bg-red-500" />
              Negatif ({keywordSummary.counts.Negatif} kata)
            </span>
          </div>

          {/* daftar tag kata berwarna dengan skor koefisien */}
          <div className="mt-4 flex flex-wrap gap-2">
            {keywordSummary.items.map((item) => (
              <span
                key={`${item.sentiment}-${item.word}`}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold ${PILL_STYLES[item.sentiment]}`}
              >
                <span>{item.word}</span>
                <span
                  className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-bold ${SCORE_STYLES[item.sentiment]}`}
                >
                  +{item.coefficient.toFixed(3)}
                </span>
              </span>
            ))}
          </div>
        </div>

        <div className="clean-card flex flex-col justify-between gap-4 rounded-2xl p-6 xl:col-span-5">
          <div className="space-y-4">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-50 text-[#00AA13]">
                <Lightbulb className="h-4 w-4" />
              </div>
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Ringkasan Temuan & Rekomendasi Awal
                </h2>
                <p className="text-xs text-slate-500">
                  Evaluasi model terbaik dan catatan teknis data uji
                </p>
              </div>
            </div>

            <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-4">
              <div className="flex items-start gap-2.5">
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#00AA13]" />
                <div className="text-xs leading-relaxed text-slate-700">
                  <p className="font-semibold text-slate-900">
                    Performa Kuat pada L2 Ridge ({data.kpi.best_params})
                  </p>
                  <p className="mt-1">
                    Dari 9 kombinasi GridSearch CV, regularisasi L2 dengan{' '}
                    <code className="rounded bg-white px-1 py-0.5 font-mono text-[11px]">
                      regParam=0.01
                    </code>{' '}
                    menghasilkan akurasi uji{' '}
                    <strong className="text-slate-900">
                      {formatPct(data.kpi.accuracy)}
                    </strong>{' '}
                    dan Weighted F1-Score{' '}
                    <strong className="text-slate-900">
                      {formatPct(data.kpi.f1_score)}
                    </strong>
                    , sangat andal memisahkan sentimen Positif (F1 92,88%) dan
                    Negatif (F1 79,63%).
                  </p>
                </div>
              </div>
            </div>

            <div className="rounded-xl border border-amber-200 bg-amber-50/80 p-4">
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                <div className="text-xs leading-relaxed text-slate-700">
                  <p className="font-semibold text-slate-900">
                    Catatan Teknis: Recall Kelas Netral Rendah
                  </p>
                  <p className="mt-1">
                    Kelas Netral hanya menyumbang{' '}
                    <strong className="text-slate-900">4,05%</strong> dari total
                    ulasan (17.882 dari 441.511). Akibat{' '}
                    <em>class imbalance</em> dan kosakata yang tumpang tindih
                    dengan kelas Positif/Negatif, Recall Netral tercatat{' '}
                    <strong className="text-slate-900">
                      {neutralMetric
                        ? formatPct(neutralMetric.Recall * 100)
                        : '4,32%'}
                    </strong>{' '}
                    (F1{' '}
                    {neutralMetric
                      ? formatPct(neutralMetric['F1-Score'] * 100)
                      : '7,19%'}
                    ).
                  </p>
                </div>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-xs text-slate-600">
            <strong className="text-slate-800">Rekomendasi lanjutan:</strong>{' '}
            Terapkan <em>class weighting</em> atau <em>oversampling</em> pada
            kelas Netral serta tambahkan fitur <em>n-gram</em> untuk menangkap
            kalimat pujian bersyarat (misal "bagus tapi mahal").
          </div>
        </div>
      </section>
    </div>
  )
}
