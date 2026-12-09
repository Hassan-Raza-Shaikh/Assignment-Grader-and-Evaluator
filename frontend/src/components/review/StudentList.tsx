import { CheckCircle2, Search } from 'lucide-react'
import { useEffect, useRef } from 'react'
import type { RunDetail, Student } from '../../types'
import { cx, fmt, inputClass } from '../ui'
import { displayName, flagsFor, needsAttention } from './util'

export type ListFilter = 'all' | 'attention' | 'todo' | 'done'

export function filterStudents(run: RunDetail, filter: ListFilter, query: string): Student[] {
  const q = query.trim().toLowerCase()
  return run.students
    .filter((s) => filter === 'all' || (filter === 'attention' && needsAttention(run, s)) ||
      (filter === 'todo' && !run.reviewed.includes(s.student_id)) || (filter === 'done' && run.reviewed.includes(s.student_id)))
    .filter((s) => !q || [s.student_name, s.roll_number, s.student_id].some((x) => x.toLowerCase().includes(q)))
}

export default function StudentList({ run, students, current, onPick, filter, setFilter, query, setQuery }: {
  run: RunDetail; students: Student[]; current: string; onPick: (sid: string) => void
  filter: ListFilter; setFilter: (f: ListFilter) => void; query: string; setQuery: (q: string) => void
}) {
  const activeRef = useRef<HTMLButtonElement>(null)
  useEffect(() => { activeRef.current?.scrollIntoView({ block: 'nearest' }) }, [current])
  const counts = {
    all: run.students.length,
    attention: run.students.filter((s) => needsAttention(run, s)).length,
    todo: run.students.filter((s) => !run.reviewed.includes(s.student_id)).length,
    done: run.reviewed.filter((sid) => run.students.some((s) => s.student_id === sid)).length,
  }
  const tabs: [ListFilter, string][] = [['all', 'All'], ['attention', 'Check'], ['todo', 'To do'], ['done', 'Done']]

  return (
    <div className="flex h-full flex-col">
      <div className="space-y-2.5 border-b border-slate-200 p-3">
        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-slate-400" />
          <input className={cx(inputClass, 'h-8 py-1 pl-8 text-[13px]')} placeholder="Name or roll number" value={query}
            onChange={(e) => setQuery(e.target.value)} />
        </div>
        <div className="grid grid-cols-4 gap-0.5 rounded-lg bg-slate-100 p-0.5">
          {tabs.map(([key, label]) => (
            <button key={key} onClick={() => setFilter(key)} title={key === 'attention' ? 'Has parts to check (marks deducted, flagged) or unread pages' : undefined}
              className={cx('whitespace-nowrap rounded-md px-0.5 py-1 text-[11.5px] font-medium', filter === key ? 'bg-white shadow-sm text-ink' : 'text-slate-500 hover:text-slate-800')}>
              {label} <span className="tabular-nums text-slate-400">{counts[key]}</span>
            </button>
          ))}
        </div>
      </div>
      <div className="flex-1 overflow-y-auto scroll-thin">
        {students.length === 0 && <div className="p-4 text-center text-sm text-slate-400">No students match.</div>}
        {students.map((s) => {
          const flags = flagsFor(run, s.student_id).length
          const high = s.questions.filter((q) => q.risk === 'high').length
          const check = s.questions.filter((q) => q.risk === 'high' || q.risk === 'medium').length
          const done = run.reviewed.includes(s.student_id)
          const active = s.student_id === current
          return (
            <button key={s.student_id} ref={active ? activeRef : undefined} onClick={() => onPick(s.student_id)}
              className={cx('flex w-full items-center gap-2.5 border-l-2 px-3 py-2.5 text-left transition-colors',
                active ? 'border-brand-600 bg-brand-50' : 'border-transparent hover:bg-slate-50')}>
              {done ? <CheckCircle2 className="size-4 shrink-0 text-emerald-500" /> : <span className="size-4 shrink-0 rounded-full border-2 border-slate-300" />}
              <span className="min-w-0 flex-1">
                <span className={cx('block truncate text-[13px] font-medium', !s.student_name && 'italic text-slate-500')}>{displayName(s)}</span>
                <span className="block truncate text-[11px] text-slate-400">{s.roll_number || 'no roll number'}</span>
              </span>
              <span className="flex shrink-0 flex-col items-end gap-0.5">
                <span className="text-[13px] font-semibold tabular-nums">{fmt(s.total)}<span className="font-normal text-slate-400">/{fmt(run.total_marks)}</span></span>
                {!s.complete ? <span className="text-[10px] font-semibold uppercase text-red-600">incomplete</span>
                  : high > 0 ? <span className="text-[10px] font-semibold text-red-600" title={`${check} part(s) to check, ${high} first`}>{high} to check first</span>
                  : check > 0 ? <span className="text-[10px] font-semibold text-amber-600">{check} to check</span>
                  : flags > 0 ? <span className="text-[10px] font-semibold text-slate-400">{flags} note{flags > 1 ? 's' : ''}</span> : null}
              </span>
            </button>
          )
        })}
      </div>
    </div>
  )
}
