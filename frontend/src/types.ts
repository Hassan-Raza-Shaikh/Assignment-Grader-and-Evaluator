// Shapes of the JSON the Python server returns. They mirror src/gradeai/marking/schemas.py and
// src/gradeai/api/app.py; if a field changes there, change it here too.

export interface Criterion {
  id: string
  description: string
  marks: number
}

export interface Question {
  id: string
  text: string
  max_marks: number
  criteria: Criterion[]
  model_answer: string
}

export interface Rubric {
  title: string
  questions: Question[]
  approved: boolean
  notes: string
}

export interface ModelInfo {
  name: string
  level: 'good' | 'info' | 'warn'
  note: string
}

export interface Job {
  id: string
  kind: 'grade' | 'retry' | 'remark'
  title: string
  status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled' | 'interrupted'
  progress: number
  message: string
  log: string[]
  created: string
  elapsed: number
  eta: number | null
  run_id: string | null
  error: string
  resumed_by: string | null
}

export interface Status {
  ollama: boolean
  ollama_error: string
  models: ModelInfo[]
  default_model: string
  second_opinion_available: boolean
  work_dir: string
  job: Job | null
  platform: string
}

export interface SavedRubric {
  id: string
  title: string
  total_marks: number
  parts: number
  saved: string
}

export interface ScannedSubmission {
  id: string
  files: string[]
  n_files: number
  pages: number
  likely_not_script: boolean
}

export interface ScanResult {
  folder: string
  submissions: ScannedSubmission[]
  skipped: string[]
}

export interface RunSummary {
  id: string
  label: string
  title: string
  created: string
  model: string
  student_count: number
  total_marks: number
  average: number | null
  flag_count: number
  incomplete: number
  reviewed_count: number
  changes: number
  seconds: number | null
  pages: number | null
  broken?: boolean
}

export interface CriterionMark {
  criterion_id: string
  awarded: number
  reason: string
  evidence: string
}

export interface GradedQuestion {
  question_id: string
  max_marks: number
  awarded: number
  answer_text: string
  criteria: CriterionMark[]
  comment: string
  confidence: string
  legible: boolean
  second_opinion: number | null
  pages: number[]
  risk: 'high' | 'medium' | 'low' | 'none'
}

export interface Student {
  student_id: string
  student_name: string
  roll_number: string
  source_files: string[]
  pages: number
  page_urls: string[]
  unread_pages: number[]
  questions: GradedQuestion[]
  model: string
  total: number
  complete: boolean
  risk_score: number
}

export interface Flag {
  student_id: string
  question_id: string
  kind: string
  detail: string
  label: string
}

export interface Override {
  student_id: string
  question_id?: string
  criterion_id?: string
  field?: string
  old: number | string
  new: number | string
  reason?: string
  reviewer: string
  time: string
}

export interface RunDetail extends RunSummary {
  meta: Record<string, unknown>
  rubric: Rubric
  students: Student[]
  flags: Flag[]
  overrides: Override[]
  reviewed: string[]
  remark_candidates: number
}
