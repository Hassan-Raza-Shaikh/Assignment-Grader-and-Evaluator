// New batch: 1 Rubric → 2 Scripts → 3 Check & start. The half-made batch lives in localStorage (state.tsx),
// so a refresh or a closed tab keeps the rubric and the chosen scripts.

import { Check, RotateCcw } from 'lucide-react'
import { useState } from 'react'
import { Button, cx, PageHeader } from '../components/ui'
import { useApp } from '../state'
import StepRubric from './new/StepRubric'
import StepScripts from './new/StepScripts'
import StepStart from './new/StepStart'

const STEPS = ['Rubric', 'Scripts', 'Check & start']

export default function NewBatch() {
  const { draft, resetDraft } = useApp()
  const done = [draft.rubricApproved, draft.selected.length > 0, false]
  const firstOpen = done.findIndex((d) => !d)
  const [step, setStep] = useState(firstOpen === -1 ? 2 : firstOpen)
  const canOpen = (i: number) => i === 0 || done.slice(0, i).every(Boolean)

  return (
    <>
      <PageHeader title="New marking batch"
        subtitle="Set the rubric, choose the scripts, and start. You review every mark before anything is exported."
        actions={(draft.rubric || draft.folder) && (
          <Button variant="ghost" icon={<RotateCcw className="size-4" />}
            onClick={() => { if (confirm('Clear this batch setup and start again?')) { resetDraft(); setStep(0) } }}>
            Start over
          </Button>
        )} />

      <ol className="mb-7 flex items-center gap-2">
        {STEPS.map((label, i) => (
          <li key={label} className="flex flex-1 items-center gap-2">
            <button disabled={!canOpen(i)} onClick={() => setStep(i)}
              className={cx('flex w-full items-center gap-3 rounded-xl px-4 py-3 text-left ring-1 transition-colors disabled:cursor-not-allowed',
                step === i ? 'bg-white ring-brand-500 shadow-sm' : 'bg-white/60 ring-slate-200 hover:bg-white disabled:opacity-60')}>
              <span className={cx('grid size-7 shrink-0 place-items-center rounded-full text-sm font-semibold',
                done[i] ? 'bg-emerald-500 text-white' : step === i ? 'bg-brand-600 text-white' : 'bg-slate-200 text-slate-600')}>
                {done[i] ? <Check className="size-4" /> : i + 1}
              </span>
              <span>
                <span className="block text-[11px] font-medium uppercase tracking-wide text-slate-400">Step {i + 1}</span>
                <span className="block text-sm font-semibold">{label}</span>
              </span>
            </button>
          </li>
        ))}
      </ol>

      {step === 0 && <StepRubric onNext={() => setStep(1)} />}
      {step === 1 && <StepScripts onBack={() => setStep(0)} onNext={() => setStep(2)} />}
      {step === 2 && <StepStart onBack={() => setStep(1)} />}
    </>
  )
}
