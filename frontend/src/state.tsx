// App-wide state: server status (models, running job) and the batch being set up.
// The batch draft is saved in localStorage, so closing the tab mid-setup does not lose the rubric.

import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from 'react'
import { api } from './api'
import { useInterval, useStoredState } from './hooks'
import type { Rubric, ScanResult, Status } from './types'

export interface Draft {
  rubric: Rubric | null
  rubricApproved: boolean
  folder: string
  scan: ScanResult | null
  selected: string[]
  model: string
  secondOpinion: boolean
  consistency: boolean
}

export const EMPTY_DRAFT: Draft = {
  rubric: null, rubricApproved: false, folder: '', scan: null, selected: [],
  model: '', secondOpinion: true, consistency: true,
}

interface AppState {
  status: Status | null
  statusError: string
  refreshStatus: () => Promise<void>
  draft: Draft
  setDraft: (d: Draft | ((d: Draft) => Draft)) => void
  resetDraft: () => void
  reviewer: string
  setReviewer: (name: string) => void
}

const Ctx = createContext<AppState | null>(null)

export function AppStateProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<Status | null>(null)
  const [statusError, setStatusError] = useState('')
  const [draft, setDraft] = useStoredState<Draft>('gradeai.draft.v1', EMPTY_DRAFT)
  const [reviewer, setReviewer] = useStoredState<string>('gradeai.reviewer', '')

  const refreshStatus = useCallback(async () => {
    try {
      setStatus(await api.status())
      setStatusError('')
    } catch (e) {
      setStatusError((e as Error).message)
    }
  }, [])

  useEffect(() => { refreshStatus() }, [refreshStatus])
  useInterval(refreshStatus, 4000)  // keeps the model list and the "job running" banner current

  const resetDraft = useCallback(() => setDraft(EMPTY_DRAFT), [setDraft])
  return (
    <Ctx.Provider value={{ status, statusError, refreshStatus, draft, setDraft, resetDraft, reviewer, setReviewer }}>
      {children}
    </Ctx.Provider>
  )
}

export function useApp() {
  const v = useContext(Ctx)
  if (!v) throw new Error('useApp must be used inside AppStateProvider')
  return v
}
