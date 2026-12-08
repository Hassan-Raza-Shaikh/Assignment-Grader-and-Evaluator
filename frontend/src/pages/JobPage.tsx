import { CheckCircle2, CircleStop, OctagonAlert, PauseCircle, RotateCcw, Sparkles } from 'lucide-react'
import { useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api } from '../api'
import { Button, Callout, Card, cx, duration, PageHeader, ProgressBar, Spinner, Stat, useToast } from '../components/ui'
import { useInterval, useLoad } from '../hooks'
import { useApp } from '../state'

export default function JobPage() {
  const { jobId = '' } = useParams()
  const job = useLoad(() => api.job(jobId), [jobId])
  const { refreshStatus } = useApp()
  const toast = useToast()
  const navigate = useNavigate()
  const [acting, setActing] = useState(false)
  const j = job.data
  const active = !!j && (j.status === 'running' || j.status === 'queued')

  // Ask for progress every second while the job runs; stop asking once it has finished.
  useInterval(async () => {
    try {
      const next = await api.job(jobId)
      job.setData(next)
      if (next.status !== 'running' && next.status !== 'queued') refreshStatus()
    } catch { /* a missed poll is fine; the next one will catch up */ }
  }, 1000, active)

  async function act(fn: () => Promise<{ id: string }>, go = false) {
    setActing(true)
    try {
      const res = await fn()
      await refreshStatus()
      if (go) navigate(`/jobs/${res.id}`)
      else job.reload()
    } catch (e) {
      toast((e as Error).message, 'error')
    } finally {
      setActing(false)
    }
  }

  if (!j) return job.error ? <Callout tone="red" title="Job not found">{job.error}</Callout> : <Spinner label="Loading…" />

  const head = {
    running: { icon: <Sparkles className="size-6 text-brand-600" />, text: 'Marking in progress' },
    queued: { icon: <Sparkles className="size-6 text-brand-600" />, text: 'Starting…' },
    done: { icon: <CheckCircle2 className="size-6 text-emerald-600" />, text: 'Marking finished' },
    failed: { icon: <OctagonAlert className="size-6 text-red-600" />, text: 'Marking failed' },
    cancelled: { icon: <PauseCircle className="size-6 text-amber-600" />, text: 'Stopped' },
    interrupted: { icon: <PauseCircle className="size-6 text-amber-600" />, text: 'Interrupted' },
  }[j.status]

  return (
    <>
      <PageHeader title={<span className="flex items-center gap-3">{head.icon}{head.text}</span>} subtitle={j.title} />

      <Card className="p-6">
        <div className="mb-3 flex items-end justify-between">
          <div className="text-4xl font-semibold tabular-nums tracking-tight">{Math.round(j.progress * 100)}%</div>
          <div className="flex gap-2">
            {active && <Button variant="secondary" icon={<CircleStop className="size-4" />} loading={acting}
              onClick={() => act(() => api.cancelJob(j.id))}>Stop</Button>}
            {['cancelled', 'interrupted', 'failed'].includes(j.status) && !j.resumed_by && (
              <Button variant="primary" icon={<RotateCcw className="size-4" />} loading={acting}
                onClick={() => act(() => api.resumeJob(j.id), true)}>Resume</Button>
            )}
            {j.resumed_by && <Link to={`/jobs/${j.resumed_by}`} className="text-sm font-medium text-brand-600 underline">See the resumed job</Link>}
            {j.status === 'done' && j.run_id && (
              <Button variant="primary" size="lg" onClick={() => navigate(`/review/${j.run_id}`)}>Open review</Button>
            )}
          </div>
        </div>
        <ProgressBar value={j.progress} live={active} />
        <div className={cx('mt-3 text-sm', j.status === 'failed' ? 'text-red-700' : 'text-slate-600')}>{j.message}</div>

        <div className="mt-6 grid grid-cols-3 gap-6 border-t border-slate-100 pt-5">
          <Stat label="Elapsed" value={duration(j.elapsed)} />
          <Stat label="Time left" value={j.eta != null ? `~${duration(j.eta)}` : active ? 'estimating…' : '—'}
            hint={active ? 'Pages read before are instant, so this improves as it goes.' : undefined} />
          <Stat label="Status" value={<span className="capitalize">{j.status}</span>}
            tone={j.status === 'done' ? 'green' : j.status === 'failed' ? 'red' : j.status === 'running' ? undefined : 'amber'} />
        </div>
      </Card>

      {active && (
        <p className="mt-4 text-sm text-slate-500">
          You can leave this page or close the tab: marking carries on. Keep the computer awake and the app running.
        </p>
      )}

      <Card className="mt-5">
        <div className="border-b border-slate-100 px-5 py-3 text-sm font-semibold">Activity</div>
        <pre className="max-h-80 overflow-y-auto whitespace-pre-wrap px-5 py-3 font-mono text-xs leading-relaxed text-slate-600 scroll-thin">
          {j.log.length ? [...j.log].reverse().join('\n') : 'Waiting for the first step…'}
        </pre>
      </Card>
    </>
  )
}
