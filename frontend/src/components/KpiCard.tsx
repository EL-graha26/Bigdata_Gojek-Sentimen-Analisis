import type { LucideIcon } from 'lucide-react'

interface KpiCardProps {
  title: string
  value: string
  badgeText: string
  subtitle: string
  icon: LucideIcon
  tone?: 'slate' | 'emerald' | 'red' | 'amber'
}

const TONE_MAP: Record<
  NonNullable<KpiCardProps['tone']>,
  {
    iconBox: string
    badge: string
    value: string
  }
> = {
  slate: {
    iconBox: 'bg-slate-100 text-slate-700',
    badge: 'bg-slate-100 text-slate-700 border-slate-200',
    value: 'text-slate-900',
  },
  emerald: {
    iconBox: 'bg-emerald-50 text-[#00AA13]',
    badge: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    value: 'text-emerald-700',
  },
  red: {
    iconBox: 'bg-red-50 text-red-600',
    badge: 'bg-red-50 text-red-700 border-red-200',
    value: 'text-red-700',
  },
  amber: {
    iconBox: 'bg-amber-50 text-amber-600',
    badge: 'bg-amber-50 text-amber-700 border-amber-200',
    value: 'text-amber-700',
  },
}

// kartu metrik kpi datar bersih dengan aksen warna semantik
export function KpiCard({
  title,
  value,
  badgeText,
  subtitle,
  icon: Icon,
  tone = 'slate',
}: KpiCardProps) {
  const styles = TONE_MAP[tone]

  return (
    <article className="clean-card kpi-card relative overflow-hidden rounded-2xl p-5" data-tone={tone}>
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium text-slate-500">{title}</p>
          <p className={`mt-2 text-2xl font-semibold tracking-tight tabular-nums ${styles.value}`}>
            {value}
          </p>
        </div>
        <div
          className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ${styles.iconBox}`}
        >
          <Icon className="h-5 w-5" strokeWidth={2} />
        </div>
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <span
          className={`inline-flex rounded-md border px-2 py-0.5 text-[11px] font-semibold ${styles.badge}`}
        >
          {badgeText}
        </span>
        <span className="text-xs text-slate-500">{subtitle}</span>
      </div>
    </article>
  )
}
