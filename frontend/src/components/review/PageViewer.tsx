import { ImageOff, Maximize2, ZoomIn, ZoomOut } from 'lucide-react'
import { useState } from 'react'
import type { Student } from '../../types'
import { cx } from '../ui'

/** The student's scanned pages, large, with zoom. Unread pages are marked so the instructor can see why. */
export default function PageViewer({ student, page, setPage }: { student: Student; page: number; setPage: (p: number) => void }) {
  const [zoom, setZoom] = useState(1)
  const urls = student.page_urls
  const url = urls[page]
  return (
    <div className="flex h-full flex-col bg-slate-100">
      <div className="flex items-center gap-2 border-b border-slate-200 bg-white px-3 py-2">
        <div className="flex gap-1 overflow-x-auto scroll-thin">
          {urls.map((_, i) => {
            const unread = student.unread_pages.includes(i + 1)
            return (
              <button key={i} onClick={() => setPage(i)} title={unread ? 'The model could not read this page' : undefined}
                className={cx('h-7 min-w-9 rounded-md px-2 text-xs font-semibold tabular-nums ring-1',
                  i === page ? 'bg-brand-600 text-white ring-brand-600' : unread ? 'bg-red-50 text-red-700 ring-red-200' : 'bg-white text-slate-600 ring-slate-200 hover:bg-slate-50')}>
                p{i + 1}
              </button>
            )
          })}
        </div>
        <div className="ml-auto flex items-center gap-1 text-slate-500">
          <button className="rounded-md p-1.5 hover:bg-slate-100" onClick={() => setZoom((z) => Math.max(0.5, z - 0.25))} aria-label="Zoom out"><ZoomOut className="size-4" /></button>
          <span className="w-11 text-center text-xs tabular-nums">{Math.round(zoom * 100)}%</span>
          <button className="rounded-md p-1.5 hover:bg-slate-100" onClick={() => setZoom((z) => Math.min(3, z + 0.25))} aria-label="Zoom in"><ZoomIn className="size-4" /></button>
          <button className="rounded-md p-1.5 hover:bg-slate-100" onClick={() => setZoom(1)} aria-label="Fit width"><Maximize2 className="size-4" /></button>
        </div>
      </div>
      <div className="flex-1 overflow-auto p-4 scroll-thin">
        {url ? (
          <img src={url} alt={`Page ${page + 1} of ${student.student_name || student.student_id}`}
            className="mx-auto rounded-md bg-white shadow-md ring-1 ring-slate-200" style={{ width: `${zoom * 100}%`, maxWidth: 'none' }} />
        ) : (
          <div className="flex h-full flex-col items-center justify-center text-sm text-slate-400">
            <ImageOff className="mb-2 size-6" /> Page image not found on this computer.
          </div>
        )}
      </div>
      <div className="border-t border-slate-200 bg-white px-3 py-1.5 text-[11px] text-slate-400">
        {student.source_files.join(', ')} · page {page + 1} of {urls.length} · keys: ←/→ pages, J/K students, R reviewed
      </div>
    </div>
  )
}
