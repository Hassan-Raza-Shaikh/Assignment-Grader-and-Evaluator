import { Clock, Cpu, FileStack, ListChecks, Play } from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../../api'
import { totalMarks } from '../../components/RubricEditor'
import { Button, Callout, Card, cx, duration, fmt, Toggle, useToast } from '../../components/ui'
import { useApp } from '../../state'

// Seconds per page measured on a 32 GB M1 Pro: synthetic scripts (experiments/results/summary/vlm_comparison/*.csv)
// at the low end, real dense handwritten scripts at the high end (8b: 108 s/page uncached, summary/real_a1, D13).
// Used only for a rough range; pages read before come from the cache and take no time.
function secondsPerPage(model: string): [number, number] {
  if (model.includes('30b')) return [35, 44]
  if (model.startsWith('qwen3-vl:8b')) return [45, 110]
  return [40, 110]
}

export default function StepStart({ onBack }: { onBack: () => void }) {
  const { draft, setDraft, status, refreshStatus, resetDraft } = useApp()
  const toast = useToast()
  const navigate = useNavigate()
  const [starting, setStarting] = useState(false)
  const models = status?.models ?? []
  const model = draft.model && models.some((m) => m.name === draft.model) ? draft.model : (models[0]?.name ?? '')
  const chosen = (draft.scan?.submissions ?? []).filter((s) => draft.selected.includes(s.id))
  const pages = chosen.reduce((n, s) => n + s.pages, 0)
  const [lo, hi] = secondsPerPage(model)
  const busy = status?.job

  async function start() {
    if (!draft.rubric) return
    setStarting(true)
    try {
      const job = await api.grade({
        rubric: draft.rubric, folder: draft.folder, student_ids: draft.selected, model,
        second_opinion: draft.secondOpinion && !!status?.second_opinion_available, consistency: draft.consistency,
      })
      resetDraft()
      await refreshStatus()
      navigate(`/jobs/${job.id}`)
    } catch (e) {
      toast((e as Error).message, 'error')
    } finally {
      setStarting(false)
    }
  }

  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_340px]">
      <div className="space-y-5">
        <Card className="p-5">
          <div className="mb-3 flex items-center gap-2 text-[15px] font-semibold"><Cpu className="size-4 text-slate-400" /> Reading model</div>
          {!status?.ollama ? (
            <Callout tone="red" title="Ollama is not running">{status?.ollama_error || 'Open the Ollama app, then come back.'}</Callout>
          ) : !models.length ? (
            <Callout tone="amber" title="No reading model installed">
              In Terminal run <code className="rounded bg-white/60 px-1">ollama pull {status.default_model}</code>, then refresh this page.
            </Callout>
          ) : (
            <div className="space-y-2">
              {models.map((m) => (
                <label key={m.name} className={cx('flex cursor-pointer items-start gap-3 rounded-lg p-3 ring-1 transition-colors',
                  model === m.name ? 'bg-brand-50/60 ring-brand-300' : 'ring-slate-200 hover:bg-slate-50')}>
                  <input type="radio" name="model" className="mt-1 accent-brand-600" checked={model === m.name}
                    onChange={() => setDraft((d) => ({ ...d, model: m.name }))} />
                  <span>
                    <span className="block font-mono text-[13px] font-semibold">{m.name}</span>
                    <span className={cx('block text-[13px]', m.level === 'warn' ? 'text-amber-700' : m.level === 'good' ? 'text-emerald-700' : 'text-slate-500')}>{m.note}</span>
                  </span>
                </label>
              ))}
            </div>
          )}
        </Card>

        <Card className="space-y-4 p-5">
          <div className="flex items-center gap-2 text-[15px] font-semibold"><ListChecks className="size-4 text-slate-400" /> Checks</div>
          <Toggle checked={draft.secondOpinion && !!status?.second_opinion_available} onChange={(v) => setDraft((d) => ({ ...d, secondOpinion: v }))}
            label="Second opinion from our trained scorer"
            hint={status?.second_opinion_available
              ? "The course's trained neural model re-scores every answer and flags large disagreements for you to check."
              : 'Not available: the trained model weights are not on this computer.'} />
          <Toggle checked={draft.consistency} onChange={(v) => setDraft((d) => ({ ...d, consistency: v }))}
            label="Cross-student consistency check"
            hint="After marking, compares answers to the same question across students and flags marks that look out of line." />
        </Card>
      </div>

      <aside className="lg:sticky lg:top-6 lg:self-start">
        <Card className="p-5">
          <div className="text-[15px] font-semibold">Ready to mark</div>
          <dl className="mt-4 space-y-3 text-sm">
            <Row icon={<ListChecks className="size-4" />} label="Rubric" value={`${draft.rubric?.title || 'Untitled'} · ${fmt(draft.rubric ? totalMarks(draft.rubric) : 0)} marks`} />
            <Row icon={<FileStack className="size-4" />} label="Scripts" value={`${chosen.length} submissions · ${pages} pages`} />
            <Row icon={<Clock className="size-4" />} label="Rough time" value={`${duration(pages * lo)} – ${duration(pages * hi)}`} />
          </dl>
          <p className="mt-4 text-xs leading-relaxed text-slate-500">
            Keep the computer awake and plugged in. You can close this tab: marking continues, and if the app is stopped it can resume
            without re-reading finished pages.
          </p>
          {busy && <div className="mt-4"><Callout tone="amber">Another job is running: {busy.title}</Callout></div>}
          <div className="mt-5 flex flex-col gap-2">
            <Button variant="primary" size="lg" icon={<Play className="size-4" />} loading={starting}
              disabled={!model || !draft.rubricApproved || !chosen.length || !!busy} onClick={start}>
              Start marking
            </Button>
            <Button variant="ghost" onClick={onBack}>Back</Button>
          </div>
        </Card>
      </aside>
    </div>
  )
}

function Row({ icon, label, value }: { icon: React.ReactNode; label: string; value: string }) {
  return (
    <div className="flex items-start gap-3">
      <span className="mt-0.5 text-slate-400">{icon}</span>
      <div><dt className="text-xs text-slate-500">{label}</dt><dd className="font-medium">{value}</dd></div>
    </div>
  )
}
