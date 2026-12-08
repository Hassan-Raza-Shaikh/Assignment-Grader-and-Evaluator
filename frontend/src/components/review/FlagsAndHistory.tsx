import { useState } from 'react'
import type { RunDetail } from '../../types'
import { Badge, Card, cx, Empty, fmtDate } from '../ui'
import { History, ShieldCheck } from 'lucide-react'
import { displayName, FLAG_TONE } from './util'

export function FlagsTab({ run, onOpen }: { run: RunDetail; onOpen: (sid: string) => void }) {
  const [kind, setKind] = useState<string | null>(null)
  const kinds = Object.entries(run.flags.reduce<Record<string, { label: string; n: number }>>((acc, f) => {
    acc[f.kind] = { label: f.label, n: (acc[f.kind]?.n ?? 0) + 1 }
    return acc
  }, {})).sort((a, b) => b[1].n - a[1].n)
  const name = (sid: string) => {
    const s = run.students.find((x) => x.student_id === sid)
    return s ? displayName(s) : sid
  }
  const shown = run.flags.filter((f) => !kind || f.kind === kind)
  if (!run.flags.length) {
    return <Empty icon={<ShieldCheck className="size-6" />} title="No flags">Nothing in this batch was marked for a second look.</Empty>
  }
  return (
    <div className="space-y-4">
      <p className="text-sm text-slate-500">
        Flags point you to marks worth a second look. They are suggestions, not errors: open the student, check the page, and change the
        mark only if you disagree.
      </p>
      <div className="flex flex-wrap gap-2">
        <button onClick={() => setKind(null)} className={cx('rounded-full px-3 py-1 text-[13px] font-medium ring-1',
          !kind ? 'bg-ink text-white ring-ink' : 'bg-white ring-slate-200 hover:bg-slate-50')}>All {run.flags.length}</button>
        {kinds.map(([k, v]) => (
          <button key={k} onClick={() => setKind(k)} className={cx('rounded-full px-3 py-1 text-[13px] font-medium ring-1',
            kind === k ? 'bg-ink text-white ring-ink' : 'bg-white ring-slate-200 hover:bg-slate-50')}>{v.label} {v.n}</button>
        ))}
      </div>
      <Card className="divide-y divide-slate-100">
        {shown.map((f, i) => (
          <button key={i} onClick={() => onOpen(f.student_id)} className="flex w-full items-start gap-3 px-4 py-3 text-left hover:bg-slate-50">
            <Badge tone={FLAG_TONE[f.kind] ?? 'slate'} className="mt-0.5 shrink-0">{f.label}</Badge>
            <span className="min-w-0 flex-1">
              <span className="text-sm font-medium">{name(f.student_id)}{f.question_id && <span className="text-slate-400"> · Q{f.question_id}</span>}</span>
              <span className="block text-[13px] text-slate-600">{f.detail}</span>
            </span>
            <span className="shrink-0 text-xs font-medium text-brand-600">Open</span>
          </button>
        ))}
      </Card>
    </div>
  )
}

export function HistoryTab({ run }: { run: RunDetail }) {
  const name = (sid: string) => {
    const s = run.students.find((x) => x.student_id === sid)
    return s ? displayName(s) : sid
  }
  if (!run.overrides.length) {
    return <Empty icon={<History className="size-6" />} title="No changes yet">Every mark or name you change is logged here with your reason.</Empty>
  }
  return (
    <Card className="overflow-hidden">
      <table className="w-full text-sm">
        <thead className="bg-slate-50 text-left text-xs font-medium uppercase tracking-wide text-slate-400">
          <tr><th className="px-4 py-2.5">When</th><th className="px-4 py-2.5">Who</th><th className="px-4 py-2.5">Student</th>
            <th className="px-4 py-2.5">What</th><th className="px-4 py-2.5">Change</th><th className="px-4 py-2.5">Reason</th></tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {[...run.overrides].reverse().map((o, i) => (
            <tr key={i}>
              <td className="whitespace-nowrap px-4 py-2.5 text-slate-500">{fmtDate(o.time)}</td>
              <td className="px-4 py-2.5">{o.reviewer}</td>
              <td className="px-4 py-2.5 font-medium">{name(o.student_id)}</td>
              <td className="px-4 py-2.5 text-slate-600">{o.field === 'identity' ? 'Name / roll' : `Q${o.question_id} ${o.criterion_id}`}</td>
              <td className="whitespace-nowrap px-4 py-2.5 tabular-nums">{String(o.old)} → <b>{String(o.new)}</b></td>
              <td className="px-4 py-2.5 text-slate-600">{o.reason ?? ''}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  )
}
