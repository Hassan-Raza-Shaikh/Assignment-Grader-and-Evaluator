// Library of approved rubrics: look at one, start a new batch with it, or remove it (moved to trash).

import { Eye, Library, Play, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../api'
import { Button, Card, Dialog, Empty, fmt, fmtDate, PageHeader, Spinner, useToast } from '../components/ui'
import { useLoad } from '../hooks'
import { useApp } from '../state'
import type { Rubric } from '../types'

export default function Rubrics() {
  const list = useLoad(api.rubrics)
  const { setDraft, draft } = useApp()
  const toast = useToast()
  const navigate = useNavigate()
  const [viewing, setViewing] = useState<{ id: string; rubric: Rubric } | null>(null)

  async function use(id: string) {
    try {
      const rubric = await api.rubric(id)
      if (draft.rubric && !confirm('Replace the rubric in the batch you are setting up?')) return
      setDraft((d) => ({ ...d, rubric, rubricApproved: true }))
      navigate('/new')
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  async function remove(id: string, title: string) {
    if (!confirm(`Remove "${title}" from the library? It is moved to data/marking/trash/rubrics.`)) return
    try {
      await api.deleteRubric(id)
      list.reload()
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  return (
    <>
      <PageHeader title="Rubrics" subtitle="Every rubric you approve is saved here, so the next section or a re-take uses exactly the same marking." />
      {list.loading && !list.data ? <Spinner label="Loading…" /> : !list.data?.length ? (
        <Empty icon={<Library className="size-6" />} title="No rubrics yet">Approve a rubric while setting up a batch and it appears here.</Empty>
      ) : (
        <Card className="divide-y divide-slate-100">
          {list.data.map((r) => (
            <div key={r.id} className="flex items-center gap-4 px-5 py-4">
              <div className="min-w-0 flex-1">
                <div className="truncate font-medium">{r.title}</div>
                <div className="text-xs text-slate-500">{r.parts} parts · {fmt(r.total_marks)} marks · saved {fmtDate(r.saved)}</div>
              </div>
              <Button size="sm" variant="ghost" icon={<Eye className="size-3.5" />}
                onClick={async () => setViewing({ id: r.id, rubric: await api.rubric(r.id) })}>View</Button>
              <Button size="sm" icon={<Play className="size-3.5" />} onClick={() => use(r.id)}>Use for a new batch</Button>
              <Button size="sm" variant="ghost" icon={<Trash2 className="size-3.5" />} onClick={() => remove(r.id, r.title)} aria-label="Remove" />
            </div>
          ))}
        </Card>
      )}

      <Dialog open={!!viewing} onClose={() => setViewing(null)} title={viewing?.rubric.title || 'Rubric'} wide
        footer={viewing && <Button variant="primary" onClick={() => use(viewing.id)}>Use for a new batch</Button>}>
        {viewing && (
          <div className="space-y-4">
            {viewing.rubric.notes && <p className="rounded-lg bg-slate-50 p-3 text-sm text-slate-600"><b>Notes:</b> {viewing.rubric.notes}</p>}
            {viewing.rubric.questions.map((q) => (
              <div key={q.id}>
                <div className="flex items-baseline justify-between"><span className="font-semibold">Q{q.id}</span><span className="text-sm text-slate-500">{fmt(q.max_marks)} marks</span></div>
                <p className="text-sm text-slate-600">{q.text}</p>
                <ul className="mt-1.5 space-y-1">
                  {q.criteria.map((c) => (
                    <li key={c.id} className="flex justify-between gap-3 text-[13px]"><span><span className="text-slate-400">{c.id}</span> {c.description}</span><span className="tabular-nums text-slate-500">{fmt(c.marks)}</span></li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        )}
      </Dialog>
    </>
  )
}
