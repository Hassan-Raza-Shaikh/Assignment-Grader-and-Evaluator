import { BookOpenCheck, CircleAlert, FolderKanban, Library, Lock, Plus } from 'lucide-react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { useApp } from '../state'
import { cx, duration, ProgressBar } from './ui'

const NAV = [
  { to: '/', label: 'Batches', icon: FolderKanban, end: true },
  { to: '/new', label: 'New batch', icon: Plus },
  { to: '/rubrics', label: 'Rubrics', icon: Library },
]

export default function Layout() {
  const { status, statusError } = useApp()
  const job = status?.job
  const { pathname } = useLocation()
  const fullBleed = pathname.startsWith('/review/')  // the review screen uses the whole window

  return (
    <div className="flex h-full">
      <aside className={cx('flex shrink-0 flex-col border-r border-slate-200 bg-white transition-[width]', fullBleed ? 'w-16' : 'w-60')}>
        <Link to="/" className={cx('flex items-center gap-2.5 pb-5 pt-6', fullBleed ? 'justify-center px-0' : 'px-5')} title="Classify">
          <div className="grid size-8 place-items-center rounded-lg bg-brand-600 text-white shadow-sm">
            <BookOpenCheck className="size-[18px]" />
          </div>
          <div className={cx(fullBleed && 'hidden')}>
            <div className="text-[15px] font-semibold leading-tight">Classify</div>
            <div className="text-[11px] text-slate-500">Handwritten script marking</div>
          </div>
        </Link>

        <nav className={cx('flex flex-col gap-0.5', fullBleed ? 'px-2' : 'px-3')}>
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink key={to} to={to} end={end} title={label}
              className={({ isActive }) => cx('flex items-center gap-2.5 rounded-lg py-2 text-sm font-medium transition-colors', fullBleed ? 'justify-center px-0' : 'px-3',
                isActive ? 'bg-brand-50 text-brand-700' : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900')}>
              <Icon className="size-4" /> {!fullBleed && label}
            </NavLink>
          ))}
        </nav>

        {job && !fullBleed && (
          <Link to={`/jobs/${job.id}`} className="mx-3 mt-5 rounded-xl bg-brand-50 p-3 ring-1 ring-brand-100 hover:ring-brand-200">
            <div className="flex items-center justify-between text-xs font-semibold text-brand-700">
              <span>{job.kind === 'grade' ? 'Grading…' : job.kind === 'remark' ? 'Re-marking…' : 'Retrying…'}</span>
              <span className="tabular-nums">{Math.round(job.progress * 100)}%</span>
            </div>
            <div className="mt-2"><ProgressBar value={job.progress} live /></div>
            <div className="mt-2 truncate text-[11px] text-brand-900/70">{job.message}</div>
            {job.eta != null && <div className="text-[11px] text-brand-900/60">about {duration(job.eta)} left</div>}
          </Link>
        )}

        <div className={cx('mt-auto space-y-3 px-5 pb-5', fullBleed && 'hidden')}>
          {statusError ? (
            <div className="flex items-start gap-2 rounded-lg bg-red-50 p-2.5 text-xs text-red-700">
              <CircleAlert className="mt-0.5 size-3.5 shrink-0" /> Server not reachable
            </div>
          ) : status && !status.ollama ? (
            <div className="flex items-start gap-2 rounded-lg bg-amber-50 p-2.5 text-xs text-amber-800">
              <CircleAlert className="mt-0.5 size-3.5 shrink-0" /> Ollama is not running. Open the Ollama app.
            </div>
          ) : status ? (
            <div className="flex items-center gap-2 text-xs text-slate-500">
              <span className="size-2 rounded-full bg-emerald-500" /> Local model ready · {status.models.length} installed
            </div>
          ) : null}
          <div className="flex items-start gap-2 text-[11px] leading-relaxed text-slate-400">
            <Lock className="mt-0.5 size-3 shrink-0" />
            Student work stays on this computer. Nothing is sent to the internet.
          </div>
        </div>
      </aside>

      <main className={cx('min-w-0 flex-1', fullBleed ? 'overflow-hidden' : 'overflow-y-auto scroll-thin')}>
        {fullBleed ? <Outlet /> : <div className="mx-auto max-w-6xl px-8 py-8"><Outlet /></div>}
      </main>
    </div>
  )
}
