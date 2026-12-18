import { create } from 'zustand'

export interface Model {
  model_id: string
  display_name: string
  family: string
  stage: string
  description: string
  parameter_count: number
  tokenizer_id: string
  context_ceiling: number
  precision: string
  artifact_sha256: string | null
  registry_version: string
  status: string
  status_reason: string | null
  runtime_state: 'cold' | 'loading' | 'resident' | 'evicting' | 'failed'
  is_default: boolean
  capabilities: Record<string, unknown>
  disabled_fields: Record<string, string>
  research: Record<string, boolean>
}

interface ModelsState {
  models: Model[]
  loadModels: () => Promise<void>
}

const API_BASE = '/v1'

export const useModelsStore = create<ModelsState>((set) => ({
  models: [],
  loadModels: async () => {
    try {
      const response = await fetch(`${API_BASE}/models`)
      if (response.ok) {
        const data = await response.json()
        set({ models: data.models })
      }
    } catch (e) {
      console.warn('[LifeLM] Failed to load models:', e)
    }
  },
}))