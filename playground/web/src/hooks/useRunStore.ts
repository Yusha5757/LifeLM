import { create } from 'zustand'
import { EventSourcePolyfill } from 'event-source-polyfill'

export interface RunConfig {
  model_id: string
  preset?: string
  config: Record<string, unknown>
  changed_from_default: string[]
}

export interface PaneEffective {
  a: RunConfig
  b?: RunConfig
}

export interface RunSnapshot {
  run_id: string
  state: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
  created_ms_ago: number
  panes: Record<string, {
    state: 'pending' | 'running' | 'completed' | 'error' | 'cancelled'
    final_text?: string
    partial_text?: string
    stop_reason?: string
    counts?: Record<string, number>
    metrics?: Record<string, number | null>
    error?: { code: string; message: string }
  }>
  last_seq: number
}

export interface QueueState {
  queued: number
  active: number
  queue_max: number
  active_max: number
  maintenance: boolean
}

interface RunState {
  currentRunId: string | null
  currentRunSecret: string | null
  currentRunMode: 'single' | 'compare'
  panesEffective: PaneEffective | null
  queueState: QueueState | null
  fetchQueue: () => Promise<void>
  createRun: (request: RunRequest) => Promise<{ run_id: string; run_secret: string; events_url: string }>
  cancelRun: (runId: string, secret: string) => Promise<void>
  getSnapshot: (runId: string, secret: string) => Promise<RunSnapshot>
  subscribeEvents: (runId: string, secret: string, lastEventId?: string) => EventSource
  clearCurrentRun: () => void
}

interface RunRequest {
  contract_version: string
  client_request_id?: string
  mode: 'single' | 'compare'
  panes: Array<{
    pane_id: 'a' | 'b'
    model_id: string
    preset?: string
    config: Record<string, unknown>
    input: string
    history: Array<{
      role: 'user' | 'assistant'
      text: string
      provenance?: string
      tool_state?: Record<string, string>
      metadata?: Record<string, unknown>
    }>
  }>
}

const API_BASE = '/v1'

function generateClientRequestId(): string {
  return crypto.randomUUID()
}

function generateRetrySecret(): string {
  const array = new Uint8Array(32)
  crypto.getRandomValues(array)
  return Array.from(array, b => b.toString(16).padStart(2, '0')).join('')
}

export const useRunStore = create<RunState>((set, get) => ({
  currentRunId: null,
  currentRunSecret: null,
  currentRunMode: 'single',
  panesEffective: null,
  queueState: null,

  fetchQueue: async () => {
    try {
      const response = await fetch(`${API_BASE}/queue`)
      if (response.ok) {
        const data = await response.json()
        set({ queueState: data })
      }
    } catch (e) {
      console.warn('[LifeLM] Failed to fetch queue:', e)
    }
  },

  createRun: async (request) => {
    const clientRequestId = generateClientRequestId()
    const clientRetrySecret = generateRetrySecret()

    const response = await fetch(`${API_BASE}/runs`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Client-Retry-Secret': clientRetrySecret,
        'X-Request-Id': clientRequestId,
      },
      body: JSON.stringify(request),
    })

    if (!response.ok) {
      const error = await response.json()
      throw new Error(error.error?.message || 'Failed to create run')
    }

    const data = await response.json()
    set({
      currentRunId: data.run_id,
      currentRunSecret: data.run_secret,
      currentRunMode: request.mode,
      panesEffective: data.effective,
    })
    return { run_id: data.run_id, run_secret: data.run_secret, events_url: data.events_url }
  },

  cancelRun: async (runId, secret) => {
    const response = await fetch(`${API_BASE}/runs/${runId}`, {
      method: 'DELETE',
      headers: { 'X-Run-Secret': secret },
    })
    if (!response.ok) throw new Error('Failed to cancel run')
    if (get().currentRunId === runId) {
      set({ currentRunId: null, currentRunSecret: null })
    }
  },

  getSnapshot: async (runId, secret) => {
    const response = await fetch(`${API_BASE}/runs/${runId}`, {
      headers: { 'X-Run-Secret': secret },
    })
    if (!response.ok) throw new Error('Failed to get snapshot')
    return response.json()
  },

  subscribeEvents: (runId, secret, lastEventId) => {
    const url = new URL(`${API_BASE}/runs/${runId}/events`, window.location.origin)
    const es = new EventSourcePolyfill(url.toString(), {
      headers: { 'X-Run-Secret': secret },
      lastEventId,
      withCredentials: false,
    } as EventSourceInit & { headers?: Record<string, string> })
    return es
  },

  clearCurrentRun: () => set({
    currentRunId: null,
    currentRunSecret: null,
    panesEffective: null,
  }),
}))

// Selector for queue state
export const useQueueState = () => useRunStore(state => state.queueState)