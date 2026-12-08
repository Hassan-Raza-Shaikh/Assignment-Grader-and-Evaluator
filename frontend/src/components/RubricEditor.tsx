// Edit a rubric as cards: one card per question part, with its criteria underneath.
// The same checks as gradeai.marking.rubric.rubric_problems run here as you type; the server checks again
// before approving, so the browser is never the only guard.

import { ArrowDown, ArrowUp, ChevronDown, ChevronRight, Plus, Trash2 } from 'lucide-react'
import { useState } from 'react'
import type { Criterion, Question, Rubric } from '../types'
import { Button, cx, fmt, fieldClass, inputClass } from './ui'

export function rubricProblems(r: Rubric): string[] {
  const problems: string[] = []
  if (!r.questions.length) problems.push('Add at least one question.')
  const ids = r.questions.map((q) => q.id.trim())
  new Set(ids.filter((id, i) => id && ids.indexOf(id) !== i)).forEach((id) => problems.push(`Question label "${id}" is used more than once.`))
  r.questions.forEach((q, n) => {
    const name = q.id.trim() ? `Question ${q.id}` : `Question #${n + 1}`
    if (!q.id.trim()) problems.push(`${name}: needs a label, e.g. 1 or 2a.`)
    if (!q.text.trim()) problems.push(`${name}: question text is empty.`)
    if (!q.criteria.length) problems.push(`${name}: add at least one criterion.`)
    const total = round(q.criteria.reduce((s, c) => s + (c.marks || 0), 0))
    if (q.criteria.length && Math.abs(total - q.max_marks) > 1e-6)
      problems.push(`${name}: criteria add up to ${fmt(total)} but the question is worth ${fmt(q.max_marks)}.`)
    if (!(q.max_marks > 0)) problems.push(`${name}: marks must be more than 0.`)
    q.criteria.forEach((c) => { if (!c.description.trim()) problems.push(`${name}, ${c.id}: say what earns these marks.`) })
  })
  return problems
}

export const totalMarks = (r: Rubric) => round(r.questions.reduce((s, q) => s + (q.max_marks || 0), 0))
const round = (x: number) => Math.round(x * 100) / 100
const renumber = (cs: Criterion[]) => cs.map((c, i) => ({ ...c, id: `C${i + 1}` }))

export function emptyQuestion(id: string): Question {
  return { id, text: '', max_marks: 0, model_answer: '', criteria: [{ id: 'C1', description: '', marks: 0 }] }
}

/** Next label after the last one: "3" → "4", "2b" → "2c", otherwise blank. */
function nextLabel(qs: Question[]) {
  const last = qs.at(-1)?.id.trim() ?? ''
  if (!last) return String(qs.length + 1)
  const num = last.match(/^(\d+)$/)
  if (num) return String(Number(num[1]) + 1)
  const letter = last.match(/^(\d+)([a-y])$/i)
  if (letter) return letter[1] + String.fromCharCode(letter[2].charCodeAt(0) + 1)
  return ''
}

export default function RubricEditor({ rubric, onChange }: { rubric: Rubric; onChange: (r: Rubric) => void }) {
  const setQ = (i: number, q: Question) => onChange({ ...rubric, questions: rubric.questions.map((x, j) => (j === i ? q : x)) })
  const move = (i: number, d: -1 | 1) => {
    const qs = [...rubric.questions]
    const j = i + d
    if (j < 0 || j >= qs.length) return
    ;[qs[i], qs[j]] = [qs[j], qs[i]]
    onChange({ ...rubric, questions: qs })
  }

  return (
    <div className="space-y-4">
      <div className="grid gap-4 md:grid-cols-2">
        <label className="block">
          <span className="mb-1.5 block text-[13px] font-medium text-slate-700">Assignment name</span>
          <input className={inputClass} value={rubric.title} placeholder="e.g. Quiz 3 · Data Structures"
            onChange={(e) => onChange({ ...rubric, title: e.target.value })} />
        </label>
        <label className="block">
          <span className="mb-1.5 block text-[13px] font-medium text-slate-700">General marking notes <span className="font-normal text-slate-400">(sent with every answer)</span></span>
          <input className={inputClass} value={rubric.notes} placeholder="e.g. Ignore spelling. Accept any correct method."
            onChange={(e) => onChange({ ...rubric, notes: e.target.value })} />
        </label>
      </div>

      {rubric.questions.map((q, i) => (
        <QuestionCard key={i} q={q} index={i} count={rubric.questions.length}
          onChange={(nq) => setQ(i, nq)} onMove={(d) => move(i, d)}
          onDelete={() => onChange({ ...rubric, questions: rubric.questions.filter((_, j) => j !== i) })} />
      ))}

      <Button icon={<Plus className="size-4" />}
        onClick={() => onChange({ ...rubric, questions: [...rubric.questions, emptyQuestion(nextLabel(rubric.questions))] })}>
        Add question
      </Button>
    </div>
  )
}

function QuestionCard({ q, index, count, onChange, onMove, onDelete }: {
  q: Question; index: number; count: number; onChange: (q: Question) => void; onMove: (d: -1 | 1) => void; onDelete: () => void
}) {
  const [showKey, setShowKey] = useState(!!q.model_answer)
  const critTotal = round(q.criteria.reduce((s, c) => s + (c.marks || 0), 0))
  const mismatch = q.criteria.length > 0 && Math.abs(critTotal - q.max_marks) > 1e-6
  const setC = (j: number, c: Partial<Criterion>) => onChange({ ...q, criteria: q.criteria.map((x, k) => (k === j ? { ...x, ...c } : x)) })

  return (
    <div className="rounded-xl bg-white ring-1 ring-slate-200">
      <div className="flex items-center gap-3 border-b border-slate-100 px-4 py-2.5">
        <span className="text-xs font-semibold uppercase tracking-wide text-slate-400">Q</span>
        <input aria-label="Question label" className={cx(fieldClass, 'w-20 font-semibold')} value={q.id}
          onChange={(e) => onChange({ ...q, id: e.target.value })} placeholder="1a" />
        <div className="flex items-center gap-2">
          <input aria-label="Marks for this question" type="number" min={0} step={0.5} className={cx(fieldClass, 'w-20 text-right tabular-nums')}
            value={Number.isFinite(q.max_marks) ? q.max_marks : 0} onChange={(e) => onChange({ ...q, max_marks: parseFloat(e.target.value) || 0 })} />
          <span className="text-sm text-slate-500">marks</span>
        </div>
        <div className="ml-auto flex items-center gap-1">
          <button className="rounded-md p-1.5 text-slate-400 hover:bg-slate-100 disabled:opacity-30" disabled={index === 0} onClick={() => onMove(-1)} aria-label="Move up"><ArrowUp className="size-4" /></button>
          <button className="rounded-md p-1.5 text-slate-400 hover:bg-slate-100 disabled:opacity-30" disabled={index === count - 1} onClick={() => onMove(1)} aria-label="Move down"><ArrowDown className="size-4" /></button>
          <button className="rounded-md p-1.5 text-slate-400 hover:bg-red-50 hover:text-red-600" onClick={onDelete} aria-label="Delete question"><Trash2 className="size-4" /></button>
        </div>
      </div>

      <div className="space-y-3 p-4">
        <textarea aria-label="Question text" rows={2} className={cx(inputClass, 'resize-y')} value={q.text}
          placeholder="Question text, as printed on the paper" onChange={(e) => onChange({ ...q, text: e.target.value })} />

        <button className="flex items-center gap-1 text-[13px] font-medium text-slate-600 hover:text-slate-900" onClick={() => setShowKey(!showKey)}>
          {showKey ? <ChevronDown className="size-4" /> : <ChevronRight className="size-4" />} Model answer / key points
          {!showKey && q.model_answer && <span className="ml-1 text-slate-400">(filled in)</span>}
        </button>
        {showKey && (
          <textarea aria-label="Model answer" rows={2} className={cx(inputClass, 'resize-y')} value={q.model_answer}
            placeholder="What a full-marks answer contains" onChange={(e) => onChange({ ...q, model_answer: e.target.value })} />
        )}

        <div className="rounded-lg bg-slate-50 p-3">
          <div className="mb-2 flex items-center justify-between text-[13px]">
            <span className="font-medium text-slate-700">Criteria: what earns the marks</span>
            <span className={cx('tabular-nums', mismatch ? 'font-semibold text-red-600' : 'text-slate-500')}>
              {fmt(critTotal)} / {fmt(q.max_marks)} marks
              {mismatch && (
                <button className="ml-2 font-medium text-brand-600 underline" onClick={() => onChange({ ...q, max_marks: critTotal })}>
                  set question to {fmt(critTotal)}
                </button>
              )}
            </span>
          </div>
          <div className="space-y-2">
            {q.criteria.map((c, j) => (
              <div key={j} className="flex items-center gap-2">
                <span className="w-7 shrink-0 text-xs font-semibold text-slate-400">{c.id}</span>
                <input aria-label={`Criterion ${c.id} description`} className={inputClass} value={c.description}
                  placeholder="e.g. States that a stack is LIFO" onChange={(e) => setC(j, { description: e.target.value })} />
                <input aria-label={`Criterion ${c.id} marks`} type="number" min={0} step={0.5} className={cx(fieldClass, 'w-20 shrink-0 text-right tabular-nums')}
                  value={Number.isFinite(c.marks) ? c.marks : 0} onChange={(e) => setC(j, { marks: parseFloat(e.target.value) || 0 })} />
                <button className="rounded-md p-1.5 text-slate-400 hover:bg-red-50 hover:text-red-600 disabled:opacity-30" disabled={q.criteria.length === 1}
                  onClick={() => onChange({ ...q, criteria: renumber(q.criteria.filter((_, k) => k !== j)) })} aria-label={`Delete criterion ${c.id}`}>
                  <Trash2 className="size-4" />
                </button>
              </div>
            ))}
          </div>
          <button className="mt-2 flex items-center gap-1 text-[13px] font-medium text-brand-600 hover:text-brand-700"
            onClick={() => onChange({ ...q, criteria: renumber([...q.criteria, { id: '', description: '', marks: 0 }]) })}>
            <Plus className="size-3.5" /> Add criterion
          </button>
        </div>
      </div>
    </div>
  )
}
