import { create } from 'zustand'

export interface Meta {
  contract_version: string
  app_version: string
  git_sha: string
  mode: 'local' | 'public'
  env: string
  synthetic: boolean
  maintenance: boolean
  features: {
    compare: boolean
    diagnostics: boolean
    candidates: boolean
    answer_options: boolean
    int8: boolean
    local_experiments: boolean
  }
  limits: Record<string, unknown>
  hardware_id: string
  release: {
    public_launch_approved: boolean
    registry_version: string
    data_version: string | null
  }
  disclaimer_version: number
  server_time: string
}

interface MetaState {
  meta: Meta | null
  fetchMeta: () => Promise<void>
  setMeta: (meta: Meta) => void
}

const API_BASE = '/v1'

export const useMetaStore = create<MetaState>((set) => ({
  meta: null,
  fetchMeta: async () => {
    try {
      const response = await fetch(`${API_BASE}/meta`, {
        headers: { 'Accept': 'application/json' },
      })
      if (response.ok) {
        const data = await response.json()
        set({ meta: data })
      }
    } catch (e) {
      console.warn('[LifeLM] Failed to fetch meta:', e)
    }
  },
  setMeta: (meta) => set({ meta }),
}))