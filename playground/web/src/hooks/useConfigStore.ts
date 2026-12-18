import { create } from 'zustand'
import { editableConfig } from '../runtime/events.mjs'

const API_BASE = '/v1'

interface ConfigState {
  config: Record<string, unknown>
  preset: string | null
  presets: Record<string, { label: string; description: string; overrides: Record<string, unknown>; resolved: Record<string, unknown>; differs_from_default: string[]; guard_enabled: boolean }>
  exposure: Record<string, unknown>
  limits: Record<string, unknown>
  loadDefaults: () => Promise<void>
  loadPresets: () => Promise<void>
  loadExposure: () => Promise<void>
  loadLimits: () => Promise<void>
  updateConfig: (patch: Record<string, unknown>) => void
  resetConfig: () => void
  setPreset: (presetId: string | null) => void
  exportConfig: () => string
  importConfig: (imported: { format: string; config: Record<string, unknown>; preset?: string | null }) => void
}

export const useConfigStore = create<ConfigState>((set, get) => ({
  config: {},
  preset: null,
  presets: {},
  exposure: {},
  limits: {},

  loadDefaults: async () => {
    try {
      const response = await fetch(`${API_BASE}/config/defaults`)
      if (response.ok) {
        const data = await response.json()
        set({ config: data as Record<string, unknown> })
      }
    } catch (e) {
      console.warn('[LifeLM] Failed to load defaults:', e)
    }
  },

  loadPresets: async () => {
    try {
      const response = await fetch(`${API_BASE}/presets`)
      if (response.ok) {
        const data = await response.json()
        const presetsMap: Record<string, any> = {}
        for (const p of data.presets) {
          presetsMap[p.preset_id] = p
        }
        set({ presets: presetsMap })
      }
    } catch (e) {
      console.warn('[LifeLM] Failed to load presets:', e)
    }
  },

  loadExposure: async () => {
    try {
      const response = await fetch(`${API_BASE}/config/schema`)
      if (response.ok) {
        const data = await response.json()
        set({ exposure: data.parameters as Record<string, unknown> })
      }
    } catch (e) {
      console.warn('[LifeLM] Failed to load exposure:', e)
    }
  },

  loadLimits: async () => {
    try {
      const response = await fetch(`${API_BASE}/meta`)
      if (response.ok) {
        const data = await response.json()
        set({ limits: data.limits as Record<string, unknown> })
      }
    } catch (e) {
      console.warn('[LifeLM] Failed to load limits:', e)
    }
  },

  updateConfig: (patch) => set((state) => ({
    config: { ...state.config, ...patch },
    preset: null, // Clear preset when manually changed
  })),

  resetConfig: () => {
    get().loadDefaults()
    set({ preset: null })
  },

  setPreset: (presetId) => {
    if (!presetId) {
      set({ preset: null })
      return
    }
    const preset = get().presets[presetId]
    if (preset) {
      set({ config: { ...preset.resolved }, preset: presetId })
    }
  },

  exportConfig: () => {
    const { config, preset } = get()
    return JSON.stringify({
      format: 'lifelm-config/1',
      timestamp: new Date().toISOString(),
      preset,
      config: editableConfig(config, get().exposure),
    }, null, 2)
  },

  importConfig: (imported: { format: string; config: Record<string, unknown>; preset?: string | null }) => {
    if (imported.format !== 'lifelm-config/1' || !imported.config || typeof imported.config !== 'object' || Array.isArray(imported.config)) throw Error('Invalid configuration format')
    const clean=editableConfig(imported.config,get().exposure)
    if(Object.keys(clean).length!==Object.keys(imported.config).length)throw Error('Unknown or noneditable configuration field')
    set(state=>({config:{...state.config,...clean},preset:null}))
  },
}))