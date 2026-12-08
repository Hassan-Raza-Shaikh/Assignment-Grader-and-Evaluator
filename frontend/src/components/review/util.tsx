import type { ReactNode } from 'react'
import type { Flag, RunDetail, Student } from '../../types'

export const displayName = (s: Student) => s.student_name || s.student_id

/** Students that need a look: unread pages or any flag. */
export function needsAttention(run: RunDetail, s: Student) {
  return !s.complete || run.flags.some((f) => f.student_id === s.student_id)
}

export function flagsFor(run: RunDetail, sid: string, qid?: string): Flag[] {
  return run.flags.filter((f) => f.student_id === sid && (qid === undefined || f.question_id === qid))
}

export const FLAG_TONE: Record<string, 'red' | 'amber' | 'blue' | 'slate'> = {
  llm_error: 'red', missing_answer: 'amber', illegible: 'amber', low_confidence: 'amber', model_disagreement: 'blue',
  inconsistent: 'blue', near_duplicate: 'red', unmapped_text: 'slate', identity: 'amber',
}

/**
 * Highlight the quoted evidence inside the transcribed answer, so the instructor sees exactly which words
 * the model relied on. Matching ignores case and spacing; a quote that is not found is simply not marked.
 */
export function highlight(text: string, quotes: string[]): ReactNode[] {
  const clean = quotes.map((q) => q.trim().replace(/^["“'‘]+|["”'’.]+$/g, '').trim()).filter((q) => q.length >= 3)
  if (!clean.length || !text) return [text]
  const pattern = clean
    .map((q) => q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/\s+/g, '\\s+'))
    .sort((a, b) => b.length - a.length)
    .join('|')
  const parts: ReactNode[] = []
  let last = 0
  for (const m of text.matchAll(new RegExp(pattern, 'gi'))) {
    if (m.index! > last) parts.push(text.slice(last, m.index))
    parts.push(<mark key={m.index} className="evidence">{m[0]}</mark>)
    last = m.index! + m[0].length
  }
  parts.push(text.slice(last))
  return parts
}

/** Marks as a colour from red (0) to green (full), for the class table. */
export function heat(fraction: number) {
  if (!isFinite(fraction)) return 'bg-slate-50'
  if (fraction >= 0.999) return 'bg-emerald-100 text-emerald-900'
  if (fraction >= 0.75) return 'bg-emerald-50 text-emerald-900'
  if (fraction >= 0.5) return 'bg-amber-50 text-amber-900'
  if (fraction > 0) return 'bg-orange-100 text-orange-900'
  return 'bg-red-100 text-red-900'
}

export function median(xs: number[]) {
  if (!xs.length) return null
  const s = [...xs].sort((a, b) => a - b)
  const m = Math.floor(s.length / 2)
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2
}
