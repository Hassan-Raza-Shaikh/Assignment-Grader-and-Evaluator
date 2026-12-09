// Every call to the Python server goes through `request`, so the safety header and error handling live in
// one place. The server only answers requests that carry X-Classify (see src/gradeai/api/app.py).

import type {
  Job, Rubric, RunDetail, RunSummary, SavedRubric, ScanResult, Status,
} from './types'

export class ApiError extends Error {
  status: number
  problems: string[]
  constructor(message: string, status: number, problems: string[] = []) {
    super(message)
    this.status = status
    this.problems = problems
  }
}

/** Turn FastAPI's error body into one readable sentence (plus a list of rubric problems, if any). */
function readError(body: unknown, status: number): ApiError {
  const detail = (body as { detail?: unknown })?.detail
  if (typeof detail === 'string') return new ApiError(detail, status)
  if (detail && typeof detail === 'object' && 'problems' in detail) {
    const problems = (detail as { problems: string[] }).problems
    return new ApiError('The rubric needs fixing first.', status, problems)
  }
  if (Array.isArray(detail)) {
    // pydantic validation errors: show the first one in plain words
    const first = detail[0] as { loc?: string[]; msg?: string }
    return new ApiError(`${first?.loc?.slice(1).join(' → ') ?? 'Request'}: ${first?.msg ?? 'invalid'}`, status)
  }
  return new ApiError(`The app server answered with an error (${status}).`, status)
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  headers.set('X-Classify', '1')
  if (init.body && !(init.body instanceof FormData)) headers.set('Content-Type', 'application/json')
  let res: Response
  try {
    res = await fetch(`/api${path}`, { ...init, headers })
  } catch {
    throw new ApiError('Cannot reach the Classify server. Is it still running? Start it with: python scripts/serve.py', 0)
  }
  const text = await res.text()
  const body = text ? JSON.parse(text) : null
  if (!res.ok) throw readError(body, res.status)
  return body as T
}

const post = <T>(path: string, data?: unknown) =>
  request<T>(path, { method: 'POST', body: data === undefined ? undefined : JSON.stringify(data) })

export const api = {
  status: () => request<Status>('/status'),

  // rubrics
  rubrics: () => request<SavedRubric[]>('/rubrics'),
  rubric: (id: string) => request<Rubric>(`/rubrics/${encodeURIComponent(id)}`),
  deleteRubric: (id: string) => request<{ ok: boolean }>(`/rubrics/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  checkRubric: (rubric: Rubric) => post<{ problems: string[]; total_marks: number }>('/rubrics/check', { rubric }),
  approveRubric: (rubric: Rubric) => post<{ id: string; rubric: Rubric }>('/rubrics', { rubric }),
  draftRubric: (paper: File[], key: File[], instructions: string, model: string) => {
    const form = new FormData()
    paper.forEach((f) => form.append('paper', f))
    key.forEach((f) => form.append('key', f))
    form.append('instructions', instructions)
    form.append('model', model)
    return request<{ rubric: Rubric; problems: string[] }>('/rubrics/draft', { method: 'POST', body: form })
  },
  rubricFromText: (scheme: string, model: string) =>
    post<{ rubric: Rubric; problems: string[] }>('/rubrics/from-text', { scheme, model }),

  // submissions
  scan: (folder: string) => post<ScanResult>('/scan', { folder }),
  preview: (folder: string, studentId: string) =>
    post<{ pages: string[] }>(`/scan/preview?student_id=${encodeURIComponent(studentId)}`, { folder }),
  upload: (files: File[]) => {
    const form = new FormData()
    files.forEach((f) => form.append('files', f, f.webkitRelativePath || f.name)) // keep subfolders: one folder = one student
    return request<{ folder: string }>('/uploads', { method: 'POST', body: form })
  },
  pickFolder: () => post<{ folder: string }>('/pick-folder'),

  // jobs
  grade: (body: {
    rubric: Rubric; folder: string; student_ids: string[]; model: string; second_opinion: boolean; consistency: boolean
  }) => post<Job>('/jobs/grade', body),
  jobs: () => request<Job[]>('/jobs'),
  job: (id: string) => request<Job>(`/jobs/${id}`),
  cancelJob: (id: string) => post<Job>(`/jobs/${id}/cancel`),
  resumeJob: (id: string) => post<Job>(`/jobs/${id}/resume`),

  // batches
  runs: () => request<RunSummary[]>('/runs'),
  run: (id: string) => request<RunDetail>(`/runs/${id}`),
  deleteRun: (id: string) => request<{ ok: boolean }>(`/runs/${id}`, { method: 'DELETE' }),
  changeMark: (id: string, body: {
    student_id: string; question_id: string; criterion_id: string; marks: number; reason: string; reviewer: string
  }) => post<RunDetail>(`/runs/${id}/marks`, body),
  changeIdentity: (id: string, sid: string, body: { student_name: string; roll_number: string; reviewer: string }) =>
    post<RunDetail>(`/runs/${id}/students/${encodeURIComponent(sid)}/identity`, body),
  setReviewed: (id: string, sid: string, done: boolean) =>
    post<{ reviewed: string[] }>(`/runs/${id}/students/${encodeURIComponent(sid)}/reviewed`, { done }),
  retry: (id: string, model?: string) => post<Job>(`/runs/${id}/retry`, { model }),
  remark: (id: string, model?: string) => post<Job>(`/runs/${id}/remark`, { model }),

  downloads: (id: string) => ({
    xlsx: `/api/runs/${id}/download/marks.xlsx`,
    zip: `/api/runs/${id}/download/feedback.zip`,
    pdf: (sid: string) => `/api/runs/${id}/download/feedback/${encodeURIComponent(sid)}.pdf`,
  }),
}
