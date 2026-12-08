import { AlertTriangle, Eye, FolderOpen, FolderUp, Info, Search, Upload } from 'lucide-react'
import { useRef, useState } from 'react'
import { api } from '../../api'
import { Badge, Button, Callout, Card, cx, Dialog, fieldClass, inputClass, Spinner, useToast } from '../../components/ui'
import { useApp } from '../../state'

export default function StepScripts({ onBack, onNext }: { onBack: () => void; onNext: () => void }) {
  const { draft, setDraft, status } = useApp()
  const toast = useToast()
  const [folder, setFolder] = useState(draft.folder)
  const [busy, setBusy] = useState<'' | 'scan' | 'pick' | 'upload'>('')
  const [filter, setFilter] = useState('')
  const [preview, setPreview] = useState<string | null>(null)
  const filesRef = useRef<HTMLInputElement>(null)
  const dirRef = useRef<HTMLInputElement>(null)
  const scan = draft.scan

  async function runScan(path = folder) {
    if (!path.trim()) return
    setBusy('scan')
    try {
      const res = await api.scan(path.trim())
      // Leave out files that look like the question paper or the key; the instructor can tick them back.
      const selected = res.submissions.filter((s) => !s.likely_not_script).map((s) => s.id)
      setDraft((d) => ({ ...d, folder: res.folder, scan: res, selected }))
      setFolder(res.folder)
    } catch (e) {
      toast((e as Error).message, 'error')
    } finally {
      setBusy('')
    }
  }

  async function pick() {
    setBusy('pick')
    try {
      const { folder: chosen } = await api.pickFolder()
      if (chosen) { setFolder(chosen); await runScan(chosen) }
    } catch (e) {
      toast((e as Error).message, 'error')
    } finally {
      setBusy('')
    }
  }

  async function upload(files: File[]) {
    const usable = files.filter((f) => !f.name.startsWith('.'))
    if (!usable.length) return
    setBusy('upload')
    try {
      const { folder: saved } = await api.upload(usable)
      setFolder(saved)
      await runScan(saved)
    } catch (e) {
      toast((e as Error).message, 'error')
    } finally {
      setBusy('')
    }
  }

  const toggle = (id: string) => setDraft((d) => ({
    ...d, selected: d.selected.includes(id) ? d.selected.filter((x) => x !== id) : [...d.selected, id],
  }))
  const shown = (scan?.submissions ?? []).filter((s) => !filter || s.id.toLowerCase().includes(filter.toLowerCase()) ||
    s.files.some((f) => f.toLowerCase().includes(filter.toLowerCase())))
  const chosen = (scan?.submissions ?? []).filter((s) => draft.selected.includes(s.id))
  const pages = chosen.reduce((n, s) => n + s.pages, 0)
  const leftOut = (scan?.submissions ?? []).filter((s) => s.likely_not_script && !draft.selected.includes(s.id))

  return (
    <div className="space-y-5">
      <Card className="p-5">
        <div className="text-[15px] font-semibold">Where are the scripts?</div>
        <p className="mt-1 text-sm text-slate-500">
          A folder of PDFs and photos, in any subfolders. Each PDF is one student; photos in the same folder are one
          student's pages. If one PDF holds a whole stack, it is split wherever a new name or roll number appears.
        </p>
        <div className="mt-4 flex gap-2">
          <div className="relative flex-1">
            <FolderOpen className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-slate-400" />
            <input className={cx(inputClass, 'pl-9')} value={folder} placeholder="/Users/you/Documents/Quiz 3 scripts"
              onChange={(e) => setFolder(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && runScan()} />
          </div>
          {status?.platform === 'darwin' && <Button onClick={pick} loading={busy === 'pick'} disabled={!!busy}>Browse…</Button>}
          <Button variant="primary" onClick={() => runScan()} loading={busy === 'scan'} disabled={!folder.trim() || !!busy}>Find scripts</Button>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-2 text-sm text-slate-500">
          <span>or upload:</span>
          <Button size="sm" variant="ghost" icon={<Upload className="size-3.5" />} onClick={() => filesRef.current?.click()} disabled={!!busy}>Files or a .zip</Button>
          <Button size="sm" variant="ghost" icon={<FolderUp className="size-3.5" />} onClick={() => dirRef.current?.click()} disabled={!!busy}>A whole folder</Button>
          {busy === 'upload' && <Spinner label="Copying files…" />}
          <input ref={filesRef} type="file" multiple className="hidden" accept=".pdf,.png,.jpg,.jpeg,.heic,.heif,.webp,.zip"
            onChange={(e) => { upload(Array.from(e.target.files ?? [])); e.target.value = '' }} />
          {/* webkitdirectory lets the browser send a folder with its subfolders */}
          <input ref={dirRef} type="file" multiple className="hidden" {...{ webkitdirectory: '' }}
            onChange={(e) => { upload(Array.from(e.target.files ?? [])); e.target.value = '' }} />
        </div>
      </Card>

      {scan && (
        <Card>
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 px-5 py-3">
            <div className="text-sm">
              <span className="font-semibold">{draft.selected.length} of {scan.submissions.length}</span> submissions chosen ·{' '}
              <span className="font-semibold">{pages}</span> pages
            </div>
            <div className="flex items-center gap-2">
              <div className="relative">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-slate-400" />
                <input className={cx(fieldClass, 'h-8 w-52 py-1 pl-8 text-[13px]')} placeholder="Filter" value={filter} onChange={(e) => setFilter(e.target.value)} />
              </div>
              <Button size="sm" variant="ghost" onClick={() => setDraft((d) => ({ ...d, selected: scan.submissions.map((s) => s.id) }))}>All</Button>
              <Button size="sm" variant="ghost" onClick={() => setDraft((d) => ({ ...d, selected: [] }))}>None</Button>
            </div>
          </div>

          {leftOut.length > 0 && (
            <div className="px-5 pt-4">
              <Callout tone="amber" icon={<AlertTriangle className="size-4" />} title="Left out: looks like a question paper, key or rubric">
                {leftOut.map((s) => s.id).join(', ')}. Tick it below if it is really a student's script.
              </Callout>
            </div>
          )}

          <div className="max-h-[460px] overflow-y-auto scroll-thin">
            <table className="w-full text-sm">
              <thead className="sticky top-0 bg-white text-left text-xs font-medium uppercase tracking-wide text-slate-400">
                <tr>
                  <th className="w-12 px-5 py-2.5" />
                  <th className="py-2.5">Submission</th>
                  <th className="py-2.5">Files</th>
                  <th className="py-2.5 text-right">Pages</th>
                  <th className="w-28 px-5 py-2.5" />
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {shown.map((s) => (
                  <tr key={s.id} className={cx('hover:bg-slate-50', !draft.selected.includes(s.id) && 'text-slate-400')}>
                    <td className="px-5 py-2.5">
                      <input type="checkbox" className="size-4 accent-brand-600" checked={draft.selected.includes(s.id)} onChange={() => toggle(s.id)}
                        aria-label={`Include ${s.id}`} />
                    </td>
                    <td className="py-2.5 font-medium">
                      {s.id} {s.likely_not_script && <Badge tone="amber" className="ml-1">paper or key?</Badge>}
                    </td>
                    <td className="max-w-xs truncate py-2.5 text-slate-500" title={s.files.join('\n')}>
                      {s.n_files === 1 ? s.files[0] : `${s.n_files} files · ${s.files[0]} …`}
                    </td>
                    <td className="py-2.5 text-right tabular-nums">{s.pages}</td>
                    <td className="px-5 py-2.5 text-right">
                      <Button size="sm" variant="ghost" icon={<Eye className="size-3.5" />} onClick={() => setPreview(s.id)}>Preview</Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {scan.skipped.length > 0 && (
            <details className="border-t border-slate-100 px-5 py-3 text-sm text-slate-500">
              <summary className="cursor-pointer"><Info className="mr-1 inline size-3.5" />{scan.skipped.length} file(s) ignored (not a PDF or image)</summary>
              <ul className="mt-2 columns-2 text-xs">{scan.skipped.map((f) => <li key={f} className="truncate">{f}</li>)}</ul>
            </details>
          )}
        </Card>
      )}

      <div className="flex justify-between">
        <Button variant="ghost" onClick={onBack}>Back</Button>
        <Button variant="primary" size="lg" disabled={!draft.selected.length} onClick={onNext}>Next: check & start</Button>
      </div>

      <PreviewDialog folder={draft.folder} id={preview} onClose={() => setPreview(null)} />
    </div>
  )
}

function PreviewDialog({ folder, id, onClose }: { folder: string; id: string | null; onClose: () => void }) {
  const [pages, setPages] = useState<string[] | null>(null)
  const [error, setError] = useState('')
  const [loadedFor, setLoadedFor] = useState<string | null>(null)
  if (id && loadedFor !== id) {
    setLoadedFor(id); setPages(null); setError('')
    api.preview(folder, id).then((r) => setPages(r.pages)).catch((e) => setError((e as Error).message))
  }
  return (
    <Dialog open={!!id} onClose={() => { onClose(); setLoadedFor(null) }} title={`Preview · ${id}`} wide>
      {error ? <Callout tone="red">{error}</Callout> : !pages ? <Spinner label="Preparing pages…" /> : (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-3">
          {pages.map((p, i) => (
            <a key={p} href={p} target="_blank" rel="noreferrer" className="block">
              <img src={p} alt={`Page ${i + 1}`} className="w-full rounded-lg ring-1 ring-slate-200" loading="lazy" />
              <div className="mt-1 text-center text-xs text-slate-500">Page {i + 1}</div>
            </a>
          ))}
        </div>
      )}
    </Dialog>
  )
}
