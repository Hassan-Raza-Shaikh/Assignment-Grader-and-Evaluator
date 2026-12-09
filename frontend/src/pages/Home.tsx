import { AlertTriangle, ChevronRight, ClipboardCheck, Flag, Plus, RotateCcw, Users } from 'lucide-react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api'
import { Badge, Button, Callout, Card, Empty, fmt, fmtDate, PageHeader, Spinner, useToast } from '../components/ui'
import { useLoad } from '../hooks'
import { useApp } from '../state'
import type { RunSummary } from '../types'

export default function Home() {
  const runs = useLoad(api.runs)
  const jobs = useLoad(api.jobs)
  const { status, refreshStatus } = useApp()
  const toast = useToast()
  const navigate = useNavigate()

  // Jobs that stopped part-way and were not resumed yet: offer to continue them.
  const stopped = (jobs.data ?? []).filter((j) => ['interrupted', 'cancelled', 'failed'].includes(j.status) && !j.resumed_by)
    .filter((j) => !(runs.data ?? []).some((r) => r.id === j.run_id) || j.kind !== 'grade')

  async function resume(id: string) {
    try {
      const job = await api.resumeJob(id)
      await refreshStatus()
      navigate(`/jobs/${job.id}`)
    } catch (e) {
      toast((e as Error).message, 'error')
    }
  }

  return (
    <>
      <PageHeader
        title="Marking batches"
        subtitle="Each batch is one set of scripts marked against one rubric. Open a batch to review marks, change them and export."
        actions={<Button variant="primary" icon={<Plus className="size-4" />} onClick={() => navigate('/new')}>New batch</Button>}
      />

      {status?.job && (
        <div className="mb-5">
          <Callout tone="blue" title={status.job.title}
            action={<Link to={`/jobs/${status.job.id}`} className="text-sm font-semibold underline">Watch progress</Link>}>
            {Math.round(status.job.progress * 100)}% · {status.job.message}
          </Callout>
        </div>
      )}

      {stopped.slice(0, 3).map((j) => (
        <div key={j.id} className="mb-3">
          <Callout tone={j.status === 'failed' ? 'red' : 'amber'} icon={<AlertTriangle className="size-4" />}
            title={`${j.status === 'failed' ? 'Failed' : 'Stopped'}: ${j.title}`}
            action={<Button size="sm" icon={<RotateCcw className="size-3.5" />} onClick={() => resume(j.id)}
              disabled={!!status?.job}>Resume</Button>}>
            {j.status === 'failed' ? j.message : 'Pages already read are kept, so resuming only does the rest.'}
          </Callout>
        </div>
      ))}

      {runs.loading && !runs.data ? <Spinner label="Loading batches…" /> : runs.error ? (
        <Callout tone="red" title="Could not load batches">{runs.error}</Callout>
      ) : !runs.data?.length ? (
        <Empty icon={<ClipboardCheck className="size-6" />} title="No batches yet"
          action={<Button variant="primary" icon={<Plus className="size-4" />} onClick={() => navigate('/new')}>Mark your first batch</Button>}>
          Set up a rubric, point Classify at a folder of scanned or photographed scripts, and it reads and marks every answer.
          You check and approve everything before exporting.
        </Empty>
      ) : (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {runs.data.map((r) => <RunCard key={r.id} run={r} />)}
        </div>
      )}
    </>
  )
}

function RunCard({ run }: { run: RunSummary }) {
  if (run.broken) {
    return (
      <Card className="p-5">
        <div className="font-medium text-red-700">This batch could not be opened</div>
        <div className="mt-1 break-all text-xs text-slate-500">{run.id}</div>
      </Card>
    )
  }
  const reviewedPct = run.student_count ? run.reviewed_count / run.student_count : 0
  return (
    <Link to={`/review/${run.id}`} className="group">
      <Card className="flex h-full flex-col p-5 transition-shadow group-hover:shadow-md group-hover:ring-brand-200">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="truncate text-base font-semibold">{run.title}</div>
            <div className="mt-0.5 text-xs text-slate-500">{fmtDate(run.created)} · {run.model}</div>
          </div>
          <ChevronRight className="size-5 shrink-0 text-slate-300 group-hover:text-brand-600" />
        </div>
        <div className="mt-4 grid grid-cols-3 gap-2">
          <div>
            <div className="text-[11px] font-medium uppercase tracking-wide text-slate-400">Students</div>
            <div className="mt-0.5 flex items-center gap-1 text-lg font-semibold tabular-nums"><Users className="size-4 text-slate-400" />{run.student_count}</div>
          </div>
          <div>
            <div className="text-[11px] font-medium uppercase tracking-wide text-slate-400">Average</div>
            <div className="mt-0.5 text-lg font-semibold tabular-nums">{fmt(run.average)}<span className="text-sm font-normal text-slate-400"> / {fmt(run.total_marks)}</span></div>
          </div>
          <div>
            <div className="text-[11px] font-medium uppercase tracking-wide text-slate-400">Flags</div>
            <div className="mt-0.5 flex items-center gap-1 text-lg font-semibold tabular-nums"><Flag className="size-4 text-amber-500" />{run.flag_count}</div>
          </div>
        </div>
        <div className="mt-auto pt-4">
          <div className="mb-1.5 flex items-center justify-between text-xs">
            <span className="text-slate-500">Reviewed {run.reviewed_count} of {run.student_count}</span>
            <span className="flex gap-1">
              {run.incomplete > 0 && <Badge tone="red">{run.incomplete} incomplete</Badge>}
              {run.changes > 0 && <Badge tone="blue">{run.changes} changed</Badge>}
              {reviewedPct === 1 && <Badge tone="green">Done</Badge>}
            </span>
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-slate-100">
            <div className="h-full rounded-full bg-emerald-500" style={{ width: `${reviewedPct * 100}%` }} />
          </div>
        </div>
      </Card>
    </Link>
  )
}
