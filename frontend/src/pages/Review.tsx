// Review & export: the screen instructors spend most time on.
// Mark tab = student list | scanned page | marks panel. Overview, Flags and History tabs cover the class.

import { ArrowLeft, FileSpreadsheet, FolderArchive, RotateCcw, Sparkles, Trash2, TriangleAlert } from 'lucide-react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { api } from '../api'
import MarksPanel from '../components/review/MarksPanel'
import Overview from '../components/review/Overview'
import { FlagsTab, HistoryTab } from '../components/review/FlagsAndHistory'
import PageViewer from '../components/review/PageViewer'
import StudentList, { filterStudents, type ListFilter } from '../components/review/StudentList'
import { flagsFor } from '../components/review/util'
import { Button, Callout, cx, Dialog, fmtDate, LinkButton, Spinner, useToast } from '../components/ui'
import { useLoad } from '../hooks'
import { useApp } from '../state'
import type { RunDetail } from '../types'

const SHOW_REMARK = false  // see the note at the button

type Tab = 'mark' | 'overview' | 'flags' | 'history'

export default function Review() {
  const { runId = '' } = useParams()
  const run = useLoad(() => api.run(runId), [runId])
  const [params, setParams] = useSearchParams()
  const { status, refreshStatus } = useApp()
  const toast = useToast()
  const navigate = useNavigate()
  const tab = (params.get('tab') as Tab) || 'mark'
  const [filter, setFilter] = useState<ListFilter>('all')
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(0)
  const [busyReviewed, setBusyReviewed] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const r = run.data

  // Problems first (unread pages, then most flags), so the instructor starts where checking matters most.
  // The order is fixed when the batch opens: clearing a flag or changing a mark must not move the student
  // you are looking at, or "next" would skip people. It is worked out again only if the set of students changes.
  const [order, setOrder] = useState<{ key: string; ids: string[] }>({ key: '', ids: [] })
  const idsKey = r ? r.id + '|' + r.students.map((s) => s.student_id).sort().join(',') : ''
  if (r && order.key !== idsKey) {
    // Risk score from the server (unread pages, then high-risk parts, then medium); flag count breaks ties.
    const score = (s: RunDetail['students'][number]) => s.risk_score * 100 + flagsFor(r, s.student_id).length
    setOrder({ key: idsKey, ids: [...r.students].sort((a, b) => score(b) - score(a)).map((s) => s.student_id) })
  }
  const ordered = useMemo<RunDetail | null>(() => {
    if (!r) return null
    const rank = new Map(order.ids.map((id, i) => [id, i]))
    return { ...r, students: [...r.students].sort((a, b) => (rank.get(a.student_id) ?? 0) - (rank.get(b.student_id) ?? 0)) }
  }, [r, order])
  const list = useMemo(() => (ordered ? filterStudents(ordered, filter, query) : []), [ordered, filter, query])
  const sid = params.get('s') || list[0]?.student_id || r?.students[0]?.student_id || ''
  const student = r?.students.find((s) => s.student_id === sid)

  const go = useCallback((next: Partial<{ s: string; tab: Tab }>) => {
    const p = new URLSearchParams(params)
    Object.entries(next).forEach(([k, v]) => (v ? p.set(k, v) : p.delete(k)))
    setParams(p, { replace: true })
    if (next.s) setPage(0)
  }, [params, setParams])

  const step = useCallback((d: 1 | -1) => {
    const i = list.findIndex((s) => s.student_id === sid)
    const next = list[i + d]
    if (next) go({ s: next.student_id })
  }, [list, sid, go])

  async function toggleReviewed() {
    if (!r || !student) return
    const done = !r.reviewed.includes(student.student_id)
    setBusyReviewed(true)
    try {
      const res = await api.setReviewed(r.id, student.student_id, done)
      run.setData({ ...r, reviewed: res.reviewed })
      if (done) {  // jump to the next student still to review in the current list
        const i = list.findIndex((s) => s.student_id === sid)
        const next = [...list.slice(i + 1), ...list.slice(0, i)].find((s) => !res.reviewed.includes(s.student_id))
        if (next) go({ s: next.student_id })
        else toast('Every student in this list is reviewed.')
      }
    } catch (e) {
      toast((e as Error).message, 'error')
    } finally {
      setBusyReviewed(false)
    }
  }

  // Keyboard: J/K or ↓/↑ next/previous student, ←/→ pages, R mark reviewed. Ignored while typing.
  useEffect(() => {
    if (tab !== 'mark') return
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName) || t.isContentEditable || e.metaKey || e.ctrlKey || e.altKey) return
      if (e.key === 'j' || e.key === 'ArrowDown') { e.preventDefault(); step(1) }
      else if (e.key === 'k' || e.key === 'ArrowUp') { e.preventDefault(); step(-1) }
      else if (e.key === 'ArrowRight' && student) setPage((p) => Math.min(student.page_urls.length - 1, p + 1))
      else if (e.key === 'ArrowLeft') setPage((p) => Math.max(0, p - 1))
      else if (e.key === 'r') toggleReviewed()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  async function retry() {
    if (!r) return
    try {
      const job = await api.retry(r.id)
      await refreshStatus()
      navigate(`/jobs/${job.id}`)
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  async function remark() {
    if (!r) return
    try {
      const job = await api.remark(r.id)
      await refreshStatus()
      navigate(`/jobs/${job.id}`)
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  async function remove() {
    if (!r) return
    try {
      await api.deleteRun(r.id)
      toast('Batch moved to data/marking/trash. You can move it back from there.')
      navigate('/')
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  if (!r) {
    return <div className="p-8">{run.error ? <Callout tone="red" title="Could not open this batch">{run.error}</Callout> : <Spinner label="Opening batch…" />}</div>
  }
  const dl = api.downloads(r.id)
  const incomplete = r.students.filter((s) => !s.complete)
  const tabs: [Tab, string, number?][] = [['mark', 'Mark'], ['overview', 'Class overview'], ['flags', 'Flags', r.flags.length], ['history', 'Changes', r.overrides.length]]

  return (
    <div className="flex h-full flex-col">
      <header className="border-b border-slate-200 bg-white px-5 pt-3">
        <div className="flex flex-wrap items-center gap-3">
          <Link to="/" className="rounded-md p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700" aria-label="Back to batches"><ArrowLeft className="size-5" /></Link>
          <div className="min-w-0">
            <h1 className="truncate text-lg font-semibold leading-tight">{r.title}</h1>
            <div className="text-xs text-slate-500">{fmtDate(r.created)} · {r.student_count} students · {r.model} · reviewed {r.reviewed.length}/{r.student_count}</div>
          </div>
          <div className="ml-auto flex items-center gap-2">
            {/* Hidden (D12): on held-out real scripts, re-marking from the instructor's corrections made 16 parts worse
                and 7 better, so it is not offered until it is shown to help. The API endpoint and tests remain. */}
            {SHOW_REMARK && r.remark_candidates > 0 && incomplete.length === 0 && (
              <Button icon={<Sparkles className="size-4 text-brand-600" />} onClick={remark} disabled={!!status?.job}
                title={`Mark ${r.remark_candidates} part(s) of students you have not reviewed again, using the marks you changed as examples of your standard. Marks you set yourself are kept.`}>
                Re-mark the rest with my changes
              </Button>
            )}
            <LinkButton href={dl.xlsx} download icon={<FileSpreadsheet className="size-4 text-emerald-600" />}>Excel</LinkButton>
            <LinkButton href={dl.zip} download icon={<FolderArchive className="size-4 text-brand-600" />}>Feedback PDFs</LinkButton>
            <Button variant="ghost" icon={<Trash2 className="size-4" />} onClick={() => setConfirmDelete(true)} aria-label="Remove batch" />
          </div>
        </div>
        <nav className="mt-2 flex gap-5">
          {tabs.map(([key, label, n]) => (
            <button key={key} onClick={() => go({ tab: key === 'mark' ? undefined : key })}
              className={cx('-mb-px border-b-2 pb-2.5 pt-1 text-sm font-medium transition-colors',
                tab === key ? 'border-brand-600 text-brand-700' : 'border-transparent text-slate-500 hover:text-slate-800')}>
              {label}{n ? <span className="ml-1.5 rounded-full bg-slate-100 px-1.5 text-xs text-slate-600">{n}</span> : null}
            </button>
          ))}
        </nav>
      </header>

      {incomplete.length > 0 && (
        <div className="border-b border-red-200 bg-red-50 px-5 py-2.5">
          <div className="flex items-center gap-3 text-sm text-red-800">
            <TriangleAlert className="size-4 shrink-0" />
            <span className="flex-1"><b>{incomplete.length} student(s) not fully read</b> ({incomplete.map((s) => s.student_name || s.student_id).join(', ')}).
              Their marks are not final, they are left out of averages, and they get no feedback PDF yet.</span>
            <Button size="sm" variant="danger" icon={<RotateCcw className="size-3.5" />} onClick={retry} disabled={!!status?.job}>Retry unread pages</Button>
          </div>
        </div>
      )}

      {tab === 'mark' ? (
        <div className="grid min-h-0 flex-1 grid-cols-[260px_minmax(0,1fr)_minmax(400px,38%)]">
          <div className="min-h-0 border-r border-slate-200 bg-white">
            <StudentList run={r} students={list} current={sid} onPick={(s) => go({ s })} filter={filter} setFilter={setFilter} query={query} setQuery={setQuery} />
          </div>
          <div className="min-h-0">{student && <PageViewer student={student} page={Math.min(page, Math.max(0, student.page_urls.length - 1))} setPage={setPage} />}</div>
          <div className="min-h-0 border-l border-slate-200">
            {student ? (
              <MarksPanel run={r} student={student} onRun={run.setData} reviewed={r.reviewed.includes(student.student_id)}
                onReviewed={toggleReviewed} busyReviewed={busyReviewed} onShowPage={setPage} page={page} />
            ) : <div className="p-6 text-sm text-slate-400">Choose a student.</div>}
          </div>
        </div>
      ) : (
        <div className="flex-1 overflow-y-auto scroll-thin">
          <div className="mx-auto max-w-7xl px-6 py-6">
            {tab === 'overview' && <Overview run={r} onOpen={(s) => go({ s, tab: undefined })} />}
            {tab === 'flags' && <FlagsTab run={r} onOpen={(s) => go({ s, tab: undefined })} />}
            {tab === 'history' && <HistoryTab run={r} />}
          </div>
        </div>
      )}

      <Dialog open={confirmDelete} onClose={() => setConfirmDelete(false)} title="Remove this batch?"
        footer={<><Button variant="ghost" onClick={() => setConfirmDelete(false)}>Keep it</Button><Button variant="danger" onClick={remove}>Move to trash</Button></>}>
        <p className="text-sm text-slate-600">
          “{r.title}” ({r.student_count} students) moves to <code className="rounded bg-slate-100 px-1">data/marking/trash</code>. Nothing is
          deleted; you can move the folder back to <code className="rounded bg-slate-100 px-1">data/marking/runs</code> to restore it.
        </p>
      </Dialog>
    </div>
  )
}
