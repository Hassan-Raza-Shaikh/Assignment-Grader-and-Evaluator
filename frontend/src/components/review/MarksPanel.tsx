// Right-hand panel of the review screen: one student's marks per question and criterion, with the model's
// reason, the quoted evidence, flags, and the instructor's tools (change a mark, fix the name, mark reviewed).

import { Check, CheckCircle2, ChevronDown, ChevronRight, FileDown, PencilLine, Scale, TriangleAlert, X } from 'lucide-react'
import { useState } from 'react'
import { api } from '../../api'
import { useApp } from '../../state'
import type { Criterion, CriterionMark, GradedQuestion, RunDetail, Student } from '../../types'
import { Badge, Button, cx, fmt, fieldClass, inputClass, useToast } from '../ui'
import { displayName, FLAG_TONE, flagsFor, highlight, RISK } from './util'

const CHANGE = /\s*\[Changed by (.*?) to ([\d.]+): (.*?)\]/g

/** Split the stored reason into the model's words and the list of instructor changes appended to it. */
function splitReason(reason: string) {
  const changes = [...reason.matchAll(CHANGE)].map((m) => ({ who: m[1], to: m[2], why: m[3] }))
  return { model: reason.replace(CHANGE, '').trim(), changes }
}

export default function MarksPanel({ run, student, onRun, reviewed, onReviewed, busyReviewed, onShowPage, page }: {
  run: RunDetail; student: Student; onRun: (r: RunDetail) => void
  reviewed: boolean; onReviewed: () => void; busyReviewed: boolean
  onShowPage: (i: number) => void; page: number
}) {
  const risky = student.questions.filter((q) => q.risk === 'high')
  const medium = student.questions.filter((q) => q.risk === 'medium')
  const general = flagsFor(run, student.student_id).filter((f) => !f.question_id)
  const pct = run.total_marks ? (student.total / run.total_marks) * 100 : 0
  return (
    <div className="flex h-full flex-col">
      <div className="border-b border-slate-200 bg-white p-4">
        <IdentityEditor run={run} student={student} onRun={onRun} />
        <div className="mt-3 flex items-end justify-between">
          <div>
            <div className="text-3xl font-semibold tabular-nums tracking-tight">
              {fmt(student.total)}<span className="text-lg font-normal text-slate-400"> / {fmt(run.total_marks)}</span>
            </div>
            <div className="text-xs text-slate-500">{pct.toFixed(0)}% · {student.pages} page(s)</div>
          </div>
          <div className="flex gap-2">
            {student.complete && (
              <a href={api.downloads(run.id).pdf(student.student_id)} target="_blank" rel="noreferrer"
                className="inline-flex h-9 items-center gap-1.5 rounded-lg px-2.5 text-[13px] font-medium text-slate-600 ring-1 ring-slate-300 hover:bg-slate-50"
                title="This student's feedback PDF">
                <FileDown className="size-4" /> PDF
              </a>
            )}
            <Button variant={reviewed ? 'secondary' : 'primary'} loading={busyReviewed} onClick={onReviewed}
              icon={reviewed ? <CheckCircle2 className="size-4 text-emerald-600" /> : <Check className="size-4" />}
              title="Shortcut: R">
              {reviewed ? 'Reviewed' : 'Mark reviewed & next'}
            </Button>
          </div>
        </div>
      </div>

      <div className="flex-1 space-y-3 overflow-y-auto bg-slate-50 p-4 scroll-thin">
        {!student.complete && (
          <div className="rounded-lg bg-red-50 p-3 text-[13px] text-red-800 ring-1 ring-red-200">
            <b>Incomplete:</b> page {student.unread_pages.join(', ')} could not be read, so these marks are not final.
            Use <b>Retry unread pages</b> at the top.
          </div>
        )}
        {general.map((f, i) => (
          <div key={i} className="flex gap-2 rounded-lg bg-amber-50 p-3 text-[13px] text-amber-900 ring-1 ring-amber-200">
            <TriangleAlert className="mt-0.5 size-4 shrink-0" /><span className="flex-1"><b>{f.label}:</b> {f.detail}</span>
            {f.kind === 'identity' && i === general.findIndex((g) => g.kind === 'identity') && (
              <ConfirmIdentity run={run} student={student} onRun={onRun} />
            )}
          </div>
        ))}
        {(risky.length > 0 || medium.length > 0) && (
          <div className="space-y-1 rounded-lg bg-white p-3 text-[13px] text-slate-600 ring-1 ring-slate-200"
            title="On real scripts, marks were wrong about half the time for these parts and under 1 in 10 for the rest.">
            {[['Check first', risky, 'text-red-700'], ['Then', medium, 'text-amber-700']].map(([label, qs, tone]) =>
              (qs as GradedQuestion[]).length > 0 && (
                <div key={label as string}>
                  <b className="text-slate-800">{label as string}:</b>{' '}
                  {(qs as GradedQuestion[]).map((q, i) => (
                    <span key={q.question_id}>
                      {i > 0 && ', '}
                      <a href={`#q-${q.question_id}`} className={cx('font-semibold hover:underline', tone as string)}
                        onClick={() => q.pages[0] && onShowPage(q.pages[0] - 1)}>Q{q.question_id}</a>
                    </span>
                  ))}
                  {label === 'Then' && <span className="text-slate-400"> (marks deducted or hard to read)</span>}
                </div>
              ))}
          </div>
        )}
        {student.questions.map((gq) => <QuestionCard key={gq.question_id} run={run} student={student} gq={gq} onRun={onRun}
          onShowPage={onShowPage} page={page} />)}
      </div>
    </div>
  )
}

/** One click for "the name and roll number shown are right": saves them unchanged, which clears the flag. */
function ConfirmIdentity({ run, student, onRun }: { run: RunDetail; student: Student; onRun: (r: RunDetail) => void }) {
  const { reviewer } = useApp()
  const toast = useToast()
  const [saving, setSaving] = useState(false)
  if (!student.student_name && !student.roll_number) return null  // nothing to confirm; use Edit instead
  return (
    <Button size="sm" loading={saving} className="-my-1 shrink-0" onClick={async () => {
      setSaving(true)
      try {
        onRun(await api.changeIdentity(run.id, student.student_id,
          { student_name: student.student_name, roll_number: student.roll_number, reviewer: reviewer || 'Instructor' }))
      } catch (e) {
        toast((e as Error).message, 'error')
      } finally {
        setSaving(false)
      }
    }}>Name is right</Button>
  )
}

function IdentityEditor({ run, student, onRun }: { run: RunDetail; student: Student; onRun: (r: RunDetail) => void }) {
  const { reviewer } = useApp()
  const toast = useToast()
  const [editing, setEditing] = useState(false)
  const [name, setName] = useState(student.student_name)
  const [roll, setRoll] = useState(student.roll_number)
  const [saving, setSaving] = useState(false)
  const [openFor, setOpenFor] = useState(student.student_id)
  if (openFor !== student.student_id) { setOpenFor(student.student_id); setEditing(false); setName(student.student_name); setRoll(student.roll_number) }

  async function save() {
    setSaving(true)
    try {
      onRun(await api.changeIdentity(run.id, student.student_id, { student_name: name, roll_number: roll, reviewer: reviewer || 'Instructor' }))
      setEditing(false)
      toast('Name and roll number saved.')
    } catch (e) {
      toast((e as Error).message, 'error')
    } finally {
      setSaving(false)
    }
  }

  if (editing) {
    return (
      // A form, so Enter saves; Escape cancels.
      <form className="flex items-center gap-2" onSubmit={(e) => { e.preventDefault(); save() }}
        onKeyDown={(e) => { if (e.key === 'Escape') setEditing(false) }}>
        <input className={cx(inputClass, 'h-8 py-1')} value={name} onChange={(e) => setName(e.target.value)} placeholder="Student name" aria-label="Student name" autoFocus />
        <input className={cx(fieldClass, 'h-8 w-36 py-1')} value={roll} onChange={(e) => setRoll(e.target.value)} placeholder="Roll number" aria-label="Roll number" />
        <Button size="sm" variant="primary" type="submit" loading={saving}>Save</Button>
        <button type="button" className="p-1 text-slate-400 hover:text-slate-700" onClick={() => setEditing(false)} aria-label="Cancel"><X className="size-4" /></button>
      </form>
    )
  }
  return (
    <div className="flex items-start justify-between gap-2">
      <div className="min-w-0">
        <div className={cx('truncate text-lg font-semibold', !student.student_name && 'italic text-slate-500')}>{displayName(student)}</div>
        <div className="truncate text-xs text-slate-500">{student.roll_number || 'No roll number read'} · {student.source_files.join(', ')}</div>
      </div>
      <button className="flex shrink-0 items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-slate-500 hover:bg-slate-100 hover:text-slate-800"
        onClick={() => setEditing(true)} title="Fix a misread name or roll number">
        <PencilLine className="size-3.5" /> Edit
      </button>
    </div>
  )
}

function QuestionCard({ run, student, gq, onRun, onShowPage, page }: {
  run: RunDetail; student: Student; gq: GradedQuestion; onRun: (r: RunDetail) => void
  onShowPage: (i: number) => void; page: number
}) {
  const risk = RISK[gq.risk]
  const q = run.rubric.questions.find((x) => x.id === gq.question_id)
  const flags = flagsFor(run, student.student_id, gq.question_id)
  const [open, setOpen] = useState(true)
  const [showAnswer, setShowAnswer] = useState(flags.length > 0 || gq.confidence === 'low')
  const full = gq.awarded >= gq.max_marks - 1e-9
  return (
    <div id={`q-${gq.question_id}`} className={cx('scroll-mt-3 rounded-xl bg-white ring-1',
      gq.risk === 'high' ? 'ring-red-200' : flags.length ? 'ring-amber-200' : 'ring-slate-200')}>
      <button className="flex w-full items-center gap-2 px-4 py-3 text-left"
        onClick={() => { if (!open && gq.pages[0]) onShowPage(gq.pages[0] - 1); setOpen(!open) }}>
        {open ? <ChevronDown className="size-4 text-slate-400" /> : <ChevronRight className="size-4 text-slate-400" />}
        <span className="font-semibold">Q{gq.question_id}</span>
        <span className={cx('rounded-md px-1.5 text-sm font-semibold tabular-nums', full ? 'bg-emerald-50 text-emerald-700' : gq.awarded === 0 ? 'bg-red-50 text-red-700' : 'bg-amber-50 text-amber-800')}>
          {fmt(gq.awarded)} / {fmt(gq.max_marks)}
        </span>
        {risk && <span title={risk.tip}><Badge tone={risk.tone}>{risk.label}</Badge></span>}
        {gq.confidence === 'low' && <Badge tone="amber">model unsure</Badge>}
        {!gq.legible && <Badge tone="amber">hard to read</Badge>}
        {gq.second_opinion != null && (
          <span className="ml-auto flex items-center gap-1 text-xs text-slate-500" title="Our trained scorer's marks for the same answer">
            <Scale className="size-3.5" /> {fmt(gq.second_opinion, 2)}
          </span>
        )}
      </button>

      {open && (
        <div className="space-y-3 border-t border-slate-100 px-4 pb-4 pt-3">
          {q && <p className="line-clamp-3 text-[13px] text-slate-500" title={q.text}>{q.text}</p>}
          {gq.pages.length > 0 && (
            <div className="flex items-center gap-1.5 text-xs text-slate-500">
              Read from
              {gq.pages.map((p) => (
                <button key={p} onClick={() => onShowPage(p - 1)} title="Show this page"
                  className={cx('h-6 min-w-8 rounded-md px-1.5 font-semibold tabular-nums ring-1',
                    page === p - 1 ? 'bg-brand-600 text-white ring-brand-600' : 'bg-white text-slate-600 ring-slate-200 hover:bg-slate-50')}>
                  p{p}
                </button>
              ))}
            </div>
          )}
          {flags.map((f, i) => (
            <div key={i} className="flex items-start gap-2 text-[13px]">
              <Badge tone={FLAG_TONE[f.kind] ?? 'slate'}>{f.label}</Badge><span className="text-slate-600">{f.detail}</span>
            </div>
          ))}

          <div>
            <button className="flex items-center gap-1 text-xs font-semibold uppercase tracking-wide text-slate-400 hover:text-slate-600" onClick={() => setShowAnswer(!showAnswer)}>
              {showAnswer ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />} What the model read
            </button>
            {showAnswer && (
              <div className="mt-1.5 whitespace-pre-wrap rounded-lg bg-slate-50 px-3 py-2 font-mono text-[12.5px] leading-relaxed text-slate-800 ring-1 ring-slate-100">
                {gq.answer_text ? highlight(gq.answer_text, gq.criteria.map((c) => c.evidence)) : <span className="italic text-slate-400">No answer found for this part.</span>}
              </div>
            )}
          </div>

          <div className="divide-y divide-slate-100">
            {gq.criteria.map((cm) => {
              const crit = q?.criteria.find((c) => c.id === cm.criterion_id)
              return <CriterionRow key={cm.criterion_id} run={run} student={student} qid={gq.question_id} cm={cm} crit={crit} onRun={onRun} />
            })}
          </div>
          {gq.comment && <p className="text-[13px] text-slate-600"><span className="font-medium">Comment:</span> {gq.comment}</p>}
        </div>
      )}
    </div>
  )
}

function CriterionRow({ run, student, qid, cm, crit, onRun }: {
  run: RunDetail; student: Student; qid: string; cm: CriterionMark; crit?: Criterion; onRun: (r: RunDetail) => void
}) {
  const { reviewer, setReviewer } = useApp()
  const toast = useToast()
  const max = crit?.marks ?? 0
  const [editing, setEditing] = useState(false)
  const [marks, setMarks] = useState(cm.awarded)
  const [reason, setReason] = useState('')
  const [who, setWho] = useState(reviewer)
  const [saving, setSaving] = useState(false)
  const { model, changes } = splitReason(cm.reason)
  const lost = max - cm.awarded

  async function save() {
    setSaving(true)
    try {
      if (who.trim() && who !== reviewer) setReviewer(who.trim())
      onRun(await api.changeMark(run.id, {
        student_id: student.student_id, question_id: qid, criterion_id: cm.criterion_id, marks, reason, reviewer: who.trim() || 'Instructor',
      }))
      setEditing(false); setReason('')
      toast(`Q${qid} ${cm.criterion_id} set to ${fmt(marks)}. Excel and feedback updated.`)
    } catch (e) {
      toast((e as Error).message, 'error')
    } finally {
      setSaving(false)
    }
  }

  const quick = Array.from(new Set([0, max / 2, max].map((x) => Math.round(x * 2) / 2)))
  return (
    <div className="py-2.5 first:pt-0 last:pb-0">
      <div className="flex items-start gap-3">
        <div className="min-w-0 flex-1">
          <div className="text-[13px] font-medium text-slate-800">
            <span className="mr-1 text-slate-400">{cm.criterion_id}</span>{crit?.description ?? 'Criterion not in rubric'}
          </div>
          <p className="mt-1 text-[13px] leading-relaxed text-slate-600">{model}</p>
          {cm.evidence && <p className="mt-1 border-l-2 border-yellow-300 pl-2 text-[12.5px] italic text-slate-500">“{cm.evidence}”</p>}
          {changes.map((c, i) => (
            <p key={i} className="mt-1.5 rounded-md bg-brand-50 px-2 py-1 text-[12.5px] text-brand-900">
              <b>{c.who}</b> changed this to <b>{c.to}</b>: {c.why}
            </p>
          ))}
        </div>
        <div className="flex shrink-0 flex-col items-end gap-1">
          <span className={cx('text-sm font-semibold tabular-nums', lost > 1e-9 ? 'text-red-600' : 'text-emerald-700')}>
            {fmt(cm.awarded)}/{fmt(max)}
          </span>
          {!editing && (
            <button className="text-xs font-medium text-brand-600 hover:underline" onClick={() => { setMarks(cm.awarded); setEditing(true) }}>Change</button>
          )}
        </div>
      </div>

      {editing && (
        <div className="mt-2 space-y-2 rounded-lg bg-slate-50 p-3 ring-1 ring-slate-200">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[13px] text-slate-600">New marks</span>
            <input type="number" min={0} max={max} step={0.5} value={marks} autoFocus
              onChange={(e) => setMarks(Math.min(max, Math.max(0, parseFloat(e.target.value) || 0)))}
              className={cx(fieldClass, 'h-8 w-20 py-1 text-right tabular-nums')} />
            <span className="text-[13px] text-slate-400">of {fmt(max)}</span>
            <div className="ml-auto flex gap-1">
              {quick.map((v) => (
                <button key={v} onClick={() => setMarks(v)}
                  className={cx('h-7 rounded-md px-2 text-xs font-semibold ring-1', marks === v ? 'bg-brand-600 text-white ring-brand-600' : 'bg-white ring-slate-200 hover:bg-slate-100')}>
                  {fmt(v)}
                </button>
              ))}
            </div>
          </div>
          <textarea rows={2} className={inputClass} value={reason} onChange={(e) => setReason(e.target.value)}
            placeholder="Reason (required; shown to the student and kept in the log)" />
          <div className="flex items-center gap-2">
            <input className={cx(fieldClass, 'h-8 max-w-44 py-1 text-[13px]')} value={who} onChange={(e) => setWho(e.target.value)} placeholder="Your name" />
            <div className="ml-auto flex gap-2">
              <Button size="sm" variant="ghost" onClick={() => setEditing(false)}>Cancel</Button>
              <Button size="sm" variant="primary" loading={saving} disabled={!reason.trim()} onClick={save}>Save change</Button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
