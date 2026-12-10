import { CheckCircle2, ClipboardPaste, FileText, Library, PencilLine, Sparkles, Upload, X } from 'lucide-react'
import { useRef, useState, type ReactNode } from 'react'
import { api, ApiError } from '../../api'
import RubricEditor, { emptyQuestion, rubricProblems, totalMarks } from '../../components/RubricEditor'
import { Button, Callout, Card, cx, Dialog, fmt, fmtDate, inputClass, Spinner, useToast } from '../../components/ui'
import { useLoad } from '../../hooks'
import { useApp } from '../../state'
import type { Rubric } from '../../types'

const ACCEPT = '.pdf,.png,.jpg,.jpeg,.heic,.heif,.webp'

export default function StepRubric({ onNext }: { onNext: () => void }) {
  const { draft, setDraft, status } = useApp()
  const toast = useToast()
  const [mode, setMode] = useState<'paper' | 'text' | 'saved' | null>(null)
  const [approving, setApproving] = useState(false)
  const [serverProblems, setServerProblems] = useState<string[]>([])
  const model = draft.model || status?.default_model || ''

  const setRubric = (r: Rubric, approved = false) => {
    setDraft((d) => ({ ...d, rubric: r, rubricApproved: approved }))
    setServerProblems([])
  }

  async function approve() {
    if (!draft.rubric) return
    setApproving(true)
    try {
      const res = await api.approveRubric(draft.rubric)
      setRubric(res.rubric, true)
      toast('Rubric approved and saved to your library.')
      onNext()
    } catch (e) {
      if (e instanceof ApiError && e.problems.length) setServerProblems(e.problems)
      else toast((e as Error).message, 'error')
    } finally {
      setApproving(false)
    }
  }

  if (!draft.rubric) {
    return (
      <>
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          <Choice icon={<Sparkles className="size-5" />} title="Draft from the question paper" onClick={() => setMode('paper')}
            text="Upload the paper (and answer key if you have one). The local model proposes questions, marks and criteria." recommended />
          <Choice icon={<ClipboardPaste className="size-5" />} title="Paste your marking scheme" onClick={() => setMode('text')}
            text="Paste a scheme you already wrote. It is structured without changing your marks." />
          <Choice icon={<Library className="size-5" />} title="Use a saved rubric" onClick={() => setMode('saved')}
            text="Every approved rubric is saved. Reuse one for another section or a re-take." />
          <Choice icon={<PencilLine className="size-5" />} title="Type it in" onClick={() => setRubric({ title: '', notes: '', approved: false, questions: [emptyQuestion('1')] })}
            text="Start from an empty rubric and add questions yourself." />
        </div>
        <DraftFromPaper open={mode === 'paper'} onClose={() => setMode(null)} model={model} onDone={(r) => { setRubric(r); setMode(null) }} />
        <FromText open={mode === 'text'} onClose={() => setMode(null)} model={model} onDone={(r) => { setRubric(r); setMode(null) }} />
        <PickSaved open={mode === 'saved'} onClose={() => setMode(null)} onDone={(r) => { setRubric(r, true); setMode(null) }} />
      </>
    )
  }

  const problems = rubricProblems(draft.rubric)
  const shown = problems.length ? problems : serverProblems
  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_300px]">
      <RubricEditor rubric={draft.rubric} onChange={(r) => setRubric(r, false)} />

      <aside className="space-y-4 lg:sticky lg:top-6 lg:self-start">
        <Card className="p-5">
          <div className="text-[13px] font-medium text-slate-500">Rubric total</div>
          <div className="mt-1 text-3xl font-semibold tabular-nums">{fmt(totalMarks(draft.rubric))} <span className="text-base font-normal text-slate-400">marks</span></div>
          <div className="mt-1 text-sm text-slate-500">{draft.rubric.questions.length} question part(s) · {draft.rubric.questions.reduce((s, q) => s + q.criteria.length, 0)} criteria</div>

          {draft.rubricApproved ? (
            <div className="mt-4 flex items-center gap-2 rounded-lg bg-emerald-50 px-3 py-2 text-sm font-medium text-emerald-700">
              <CheckCircle2 className="size-4" /> Approved
            </div>
          ) : shown.length ? (
            <div className="mt-4 rounded-lg bg-amber-50 p-3 text-[13px] text-amber-900">
              <div className="mb-1 font-semibold">Fix before approving</div>
              <ul className="list-disc space-y-0.5 pl-4">{shown.slice(0, 8).map((p) => <li key={p}>{p}</li>)}</ul>
              {shown.length > 8 && <div className="mt-1">…and {shown.length - 8} more</div>}
            </div>
          ) : (
            <p className="mt-4 text-[13px] text-slate-500">Read it through once. Grading uses exactly this rubric.</p>
          )}

          <div className="mt-4 flex flex-col gap-2">
            {draft.rubricApproved ? (
              <Button variant="primary" size="lg" onClick={onNext}>Next: choose scripts</Button>
            ) : (
              <Button variant="primary" size="lg" disabled={problems.length > 0} loading={approving} onClick={approve}>Approve rubric</Button>
            )}
            <Button variant="ghost" onClick={() => { if (confirm('Discard this rubric?')) setDraft((d) => ({ ...d, rubric: null, rubricApproved: false })) }}>
              Choose a different rubric
            </Button>
          </div>
        </Card>
        {draft.rubric.notes.includes('[Auto-adjusted') && (
          <Callout tone="amber" title="Marks were adjusted">
            The model's criteria did not add up to some questions' marks, so they were scaled. Check those questions.
          </Callout>
        )}
      </aside>
    </div>
  )
}

function Choice({ icon, title, text, onClick, recommended }: { icon: ReactNode; title: string; text: string; onClick: () => void; recommended?: boolean }) {
  return (
    <button onClick={onClick} className="group text-left">
      <Card className={cx('h-full p-5 transition-all group-hover:-translate-y-0.5 group-hover:shadow-md group-hover:ring-brand-300', recommended && 'ring-brand-200')}>
        <div className="flex items-center justify-between">
          <div className="rounded-lg bg-brand-50 p-2 text-brand-600">{icon}</div>
          {recommended && <span className="text-[11px] font-semibold uppercase tracking-wide text-brand-600">Recommended</span>}
        </div>
        <div className="mt-4 font-semibold">{title}</div>
        <p className="mt-1 text-[13px] leading-relaxed text-slate-500">{text}</p>
      </Card>
    </button>
  )
}

function FilePick({ label, files, setFiles, optional }: { label: string; files: File[]; setFiles: (f: File[]) => void; optional?: boolean }) {
  const ref = useRef<HTMLInputElement>(null)
  return (
    <div>
      <div className="mb-1.5 text-[13px] font-medium text-slate-700">{label} {optional && <span className="font-normal text-slate-400">(optional)</span>}</div>
      <div onClick={() => ref.current?.click()}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => { e.preventDefault(); setFiles([...files, ...Array.from(e.dataTransfer.files)]) }}
        className="cursor-pointer rounded-lg border border-dashed border-slate-300 bg-slate-50 px-4 py-4 text-center text-sm text-slate-500 hover:border-brand-400 hover:bg-brand-50/40">
        <Upload className="mx-auto mb-1 size-4" /> Drop files or click · PDF or photos
        <input ref={ref} type="file" multiple accept={ACCEPT} className="hidden"
          onChange={(e) => { setFiles([...files, ...Array.from(e.target.files ?? [])]); e.target.value = '' }} />
      </div>
      {files.length > 0 && (
        <ul className="mt-2 space-y-1">
          {files.map((f, i) => (
            <li key={i} className="flex items-center gap-2 text-[13px] text-slate-700">
              <FileText className="size-3.5 text-slate-400" /> <span className="truncate">{f.name}</span>
              <button className="ml-auto text-slate-400 hover:text-red-600" onClick={() => setFiles(files.filter((_, j) => j !== i))} aria-label="Remove file"><X className="size-3.5" /></button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function DraftFromPaper({ open, onClose, model, onDone }: { open: boolean; onClose: () => void; model: string; onDone: (r: Rubric) => void }) {
  const [paper, setPaper] = useState<File[]>([])
  const [key, setKey] = useState<File[]>([])
  const [instructions, setInstructions] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function run() {
    setBusy(true); setError('')
    try {
      onDone((await api.draftRubric(paper, key, instructions, model)).rubric)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <Dialog open={open} onClose={busy ? () => {} : onClose} title="Draft a rubric from the question paper"
      footer={<><Button variant="ghost" onClick={onClose} disabled={busy}>Cancel</Button>
        <Button variant="primary" icon={<Sparkles className="size-4" />} loading={busy} disabled={!paper.length} onClick={run}>Draft rubric</Button></>}>
      <div className="space-y-4">
        <FilePick label="Question paper" files={paper} setFiles={setPaper} />
        <FilePick label="Answer key or marking guide" files={key} setFiles={setKey} optional />
        <label className="block">
          <span className="mb-1.5 block text-[13px] font-medium text-slate-700">Instructions for the marker <span className="font-normal text-slate-400">(optional)</span></span>
          <textarea rows={2} className={inputClass} value={instructions} onChange={(e) => setInstructions(e.target.value)}
            placeholder="e.g. Method marks count. Accept any valid algorithm." />
        </label>
        {busy && <Spinner label={`Reading the paper with ${model}… a few minutes; a long paper with many parts can take about 10.`} />}
        {error && <Callout tone="red">{error}</Callout>}
      </div>
    </Dialog>
  )
}

function FromText({ open, onClose, model, onDone }: { open: boolean; onClose: () => void; model: string; onDone: (r: Rubric) => void }) {
  const [scheme, setScheme] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function run() {
    setBusy(true); setError('')
    try {
      onDone((await api.rubricFromText(scheme, model)).rubric)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <Dialog open={open} onClose={busy ? () => {} : onClose} title="Paste your marking scheme" wide
      footer={<><Button variant="ghost" onClick={onClose} disabled={busy}>Cancel</Button>
        <Button variant="primary" loading={busy} disabled={!scheme.trim()} onClick={run}>Turn into a rubric</Button></>}>
      <textarea rows={12} className={cx(inputClass, 'font-mono text-[13px]')} value={scheme} onChange={(e) => setScheme(e.target.value)}
        placeholder={'Q1 (4 marks) Difference between a stack and a queue.\n  - LIFO vs FIFO: 2 marks\n  - one real use of each: 2 marks\nQ2a (2 marks) Factorise x^2 - 9 ...'} />
      <p className="mt-2 text-xs text-slate-500">Your marks and wording are kept. You can edit everything afterwards.</p>
      {busy && <div className="mt-3"><Spinner label="Structuring the scheme… usually under a minute." /></div>}
      {error && <div className="mt-3"><Callout tone="red">{error}</Callout></div>}
    </Dialog>
  )
}

function PickSaved({ open, onClose, onDone }: { open: boolean; onClose: () => void; onDone: (r: Rubric) => void }) {
  const list = useLoad(api.rubrics, [open])
  const toast = useToast()
  return (
    <Dialog open={open} onClose={onClose} title="Use a saved rubric">
      {list.loading && !list.data ? <Spinner label="Loading…" /> : !list.data?.length ? (
        <p className="text-sm text-slate-500">No saved rubrics yet. Approved rubrics appear here.</p>
      ) : (
        <ul className="divide-y divide-slate-100">
          {list.data.map((r) => (
            <li key={r.id}>
              <button className="flex w-full items-center justify-between gap-3 rounded-lg px-2 py-3 text-left hover:bg-slate-50"
                onClick={async () => { try { onDone(await api.rubric(r.id)) } catch (e) { toast((e as Error).message, 'error') } }}>
                <span>
                  <span className="block font-medium">{r.title}</span>
                  <span className="block text-xs text-slate-500">{r.parts} parts · {fmt(r.total_marks)} marks · saved {fmtDate(r.saved)}</span>
                </span>
                <span className="text-sm font-medium text-brand-600">Use</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </Dialog>
  )
}
