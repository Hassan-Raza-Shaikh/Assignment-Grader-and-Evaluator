// Class view: summary numbers, how each question went, and a sortable marks table.
// Incomplete students are left out of averages (their marks are not final) and the screen says so.

import { ArrowDownUp } from 'lucide-react'
import { useMemo, useState } from 'react'
import type { RunDetail } from '../../types'
import { Card, cx, fmt, Stat } from '../ui'
import { displayName, flagsFor, heat, median } from './util'

export default function Overview({ run, onOpen }: { run: RunDetail; onOpen: (sid: string) => void }) {
  const complete = run.students.filter((s) => s.complete)
  const totals = complete.map((s) => s.total)
  const avg = totals.length ? totals.reduce((a, b) => a + b, 0) / totals.length : null
  const [sort, setSort] = useState<{ key: string; dir: 1 | -1 }>({ key: 'name', dir: 1 })

  const rows = useMemo(() => {
    const value = (s: (typeof run.students)[number]) => {
      if (sort.key === 'name') return displayName(s).toLowerCase()
      if (sort.key === 'total') return s.total
      if (sort.key === 'flags') return flagsFor(run, s.student_id).length
      return s.questions.find((q) => q.question_id === sort.key)?.awarded ?? -1
    }
    return [...run.students].sort((a, b) => (value(a) > value(b) ? 1 : value(a) < value(b) ? -1 : 0) * sort.dir)
  }, [run, sort])

  const head = (key: string, label: string, right = true) => (
    <th className={cx('cursor-pointer select-none whitespace-nowrap px-3 py-2.5 hover:text-slate-700', right && 'text-right')}
      onClick={() => setSort((s) => ({ key, dir: s.key === key ? (-s.dir as 1 | -1) : key === 'name' ? 1 : -1 }))}>
      {label} {sort.key === key && <ArrowDownUp className="inline size-3" />}
    </th>
  )

  return (
    <div className="space-y-5">
      <Card className="grid grid-cols-2 gap-6 p-5 md:grid-cols-6">
        <Stat label="Students" value={run.students.length} />
        <Stat label="Average" value={`${fmt(avg)} / ${fmt(run.total_marks)}`}
          hint={complete.length < run.students.length ? 'Fully read students only' : avg != null ? `${((avg / run.total_marks) * 100).toFixed(0)}%` : undefined} />
        <Stat label="Median" value={fmt(median(totals))} />
        <Stat label="Highest" value={totals.length ? fmt(Math.max(...totals)) : '—'} />
        <Stat label="Lowest" value={totals.length ? fmt(Math.min(...totals)) : '—'} />
        <Stat label="Reviewed" value={`${run.reviewed.length} / ${run.students.length}`} tone={run.reviewed.length === run.students.length ? 'green' : undefined} />
      </Card>

      <div>
        <h3 className="mb-3 text-sm font-semibold text-slate-700">How each question went</h3>
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
          {run.rubric.questions.map((q) => {
            const marks = complete.map((s) => s.questions.find((g) => g.question_id === q.id)?.awarded ?? 0)
            const qavg = marks.length ? marks.reduce((a, b) => a + b, 0) / marks.length : 0
            const fullPct = marks.length ? marks.filter((m) => m >= q.max_marks - 1e-9).length / marks.length : 0
            // Histogram over the possible marks in half-mark steps (or whole marks for big questions).
            const step = q.max_marks > 10 ? Math.ceil(q.max_marks / 10) : q.max_marks > 4 ? 1 : 0.5
            const bins = Array.from({ length: Math.floor(q.max_marks / step) + 1 }, (_, i) => i * step)
            const counts = bins.map((b, i) => marks.filter((m) => m >= b - 1e-9 && (i === bins.length - 1 || m < bins[i + 1] - 1e-9)).length)
            const top = Math.max(1, ...counts)
            return (
              <Card key={q.id} className="p-4">
                <div className="flex items-baseline justify-between">
                  <span className="font-semibold">Q{q.id}</span>
                  <span className="text-sm tabular-nums text-slate-500"><b className="text-ink">{fmt(qavg, 2)}</b> / {fmt(q.max_marks)} avg</span>
                </div>
                <p className="mt-0.5 line-clamp-1 text-xs text-slate-400" title={q.text}>{q.text}</p>
                <div className="mt-3 flex h-16 items-end gap-1">
                  {counts.map((c, i) => (
                    <div key={i} className="flex h-full flex-1 flex-col justify-end" title={`${c} student(s) got ${fmt(bins[i])}`}>
                      {c > 0 && <span className="mb-0.5 text-center text-[10px] tabular-nums text-slate-500">{c}</span>}
                      <div className="w-full rounded-t bg-brand-500/80" style={{ height: `${(c / top) * 80}%`, minHeight: c ? 3 : 0 }} />
                    </div>
                  ))}
                </div>
                <div className="mt-1 flex gap-1 text-[10px] tabular-nums text-slate-400">
                  {bins.map((b) => <span key={b} className="flex-1 text-center">{fmt(b)}</span>)}
                </div>
                <div className="mt-2 text-xs text-slate-500">{(fullPct * 100).toFixed(0)}% got full marks</div>
              </Card>
            )
          })}
        </div>
      </div>

      <Card className="overflow-hidden">
        <div className="max-h-[560px] overflow-auto scroll-thin">
          <table className="w-full text-sm">
            <thead className="sticky top-0 z-10 bg-white text-xs font-medium uppercase tracking-wide text-slate-400 shadow-[0_1px_0_#e2e8f0]">
              <tr>
                {head('name', 'Student', false)}
                <th className="px-3 py-2.5 text-left">Roll no.</th>
                {run.rubric.questions.map((q) => head(q.id, `Q${q.id}`))}
                {head('total', 'Total')}
                {head('flags', 'Flags')}
                <th className="px-3 py-2.5 text-left">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {rows.map((s) => (
                <tr key={s.student_id} className="cursor-pointer hover:bg-brand-50/40" onClick={() => onOpen(s.student_id)}>
                  <td className={cx('px-3 py-2 font-medium', !s.student_name && 'italic text-slate-500')}>{displayName(s)}</td>
                  <td className="px-3 py-2 text-slate-500">{s.roll_number}</td>
                  {run.rubric.questions.map((q) => {
                    const g = s.questions.find((x) => x.question_id === q.id)
                    return (
                      <td key={q.id} className="px-1.5 py-1.5 text-right">
                        <span className={cx('inline-block min-w-10 rounded-md px-2 py-0.5 tabular-nums', heat((g?.awarded ?? 0) / q.max_marks))}>{fmt(g?.awarded)}</span>
                      </td>
                    )
                  })}
                  <td className="px-3 py-2 text-right font-semibold tabular-nums">{fmt(s.total)}</td>
                  <td className="px-3 py-2 text-right tabular-nums text-amber-600">{flagsFor(run, s.student_id).length || ''}</td>
                  <td className="px-3 py-2">
                    {!s.complete ? <span className="text-xs font-semibold text-red-600">Incomplete</span>
                      : run.reviewed.includes(s.student_id) ? <span className="text-xs font-medium text-emerald-600">Reviewed</span>
                      : <span className="text-xs text-slate-400">To review</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  )
}
