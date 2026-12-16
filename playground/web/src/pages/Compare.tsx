import { useState, useCallback, useEffect, useRef } from 'react'
import { useRunStore } from '../hooks/useRunStore'
import { useModelsStore } from '../hooks/useModelsStore'
import { useConfigStore } from '../hooks/useConfigStore'
import { PromptBox } from '../components/PromptBox'
import { ModelSelector } from '../components/ModelSelector'
import { ConversationHistory } from '../components/ConversationHistory'
import { DiagnosticsView } from '../components/DiagnosticsView'
import { RunStatus } from '../components/RunStatus'

const PANE_CONFIG = [
  { id: 'a', label: 'Pane A', color: '#5fd38d' },
  { id: 'b', label: 'Pane B', color: '#6aa7d8' },
] as const

type PaneId = 'a' | 'b'

interface PaneStateData {
  history: Array<{ role: 'user' | 'assistant'; text: string; provenance?: string }>
  input: string
  streamingText: string
  diagnostics: Array<Record<string, unknown>>
  runMetrics: Record<string, unknown> | null
  stopReason: string | null
}

export function Compare() {
  const {
    currentRunId,
    currentRunSecret,
    createRun,
    cancelRun,
    subscribeEvents,
  } = useRunStore()

  const { models, loadModels } = useModelsStore()
  const { preset } = useConfigStore()

  const [selectedModels, setSelectedModels] = useState({ a: 'final', b: 'base' })
  const [paneState, setPaneState] = useState<Record<PaneId, PaneStateData>>({
    a: { history: [], input: '', streamingText: '', diagnostics: [], runMetrics: null, stopReason: null },
    b: { history: [], input: '', streamingText: '', diagnostics: [], runMetrics: null, stopReason: null },
  })
  const [isRunning, setIsRunning] = useState(false)
  const [runError, setRunError] = useState<string | null>(null)
  const [linkedSettings, setLinkedSettings] = useState(true)
  const [sharedPrompt, setSharedPrompt] = useState(false)
  const eventSourceRef = useRef<EventSource | null>(null)

  useEffect(() => {
    loadModels()
  }, [loadModels])

  const handleSubmit = useCallback(async () => {
    if (isRunning) return

    const prompt = sharedPrompt ? paneState.a.input : null
    const paneAInput = sharedPrompt ? prompt : paneState.a.input
    const paneBInput = prompt || paneState.b.input

    if (!paneAInput?.trim() && !paneBInput?.trim()) return

    setRunError(null)
    setPaneState(prev => ({
      ...prev,
      a: { ...prev.a, streamingText: '', diagnostics: [], runMetrics: null, stopReason: null },
      b: { ...prev.b, streamingText: '', diagnostics: [], runMetrics: null, stopReason: null },
    }))
    setIsRunning(true)

    try {
      const panes = [
        {
          pane_id: 'a' as const,
          model_id: selectedModels.a,
          preset: preset ?? undefined,
          config: useConfigStore.getState().config,
          input: paneAInput || '',
          history: paneState.a.history,
        },
        {
          pane_id: 'b' as const,
          model_id: selectedModels.b,
          preset: preset ?? undefined,
          config: useConfigStore.getState().config,
          input: paneBInput || '',
          history: paneState.b.history,
        },
      ]

      const { run_id, run_secret } = await createRun({
        contract_version: '1.0.0',
        client_request_id: crypto.randomUUID(),
        mode: 'compare',
        panes,
      })

      const es = subscribeEvents(run_id, run_secret)
      eventSourceRef.current = es

      es.onmessage = (event) => {
        const data = JSON.parse(event.data)
        const paneId = data.pane_id as PaneId
        if (!paneId) return

        switch (data.event) {
          case 'pane.delta':
            setPaneState(prev => ({
              ...prev,
              [paneId]: {
                ...prev[paneId],
                streamingText: prev[paneId].streamingText.slice(0, data.data.replace_from) + data.data.text,
              },
            }))
            break
          case 'pane.diagnostic':
            setPaneState(prev => ({
              ...prev,
              [paneId]: {
                ...prev[paneId],
                diagnostics: [...prev[paneId].diagnostics, data.data],
              },
            }))
            break
          case 'pane.completed':
            setPaneState(prev => ({
              ...prev,
              [paneId]: {
                ...prev[paneId],
                streamingText: data.data.final_text,
                runMetrics: data.data.metrics,
                stopReason: data.data.stop_reason,
                history: [
                  ...prev[paneId].history,
                  { role: 'user', text: data.data.replay?.input || '' },
                  { role: 'assistant', text: data.data.final_text, provenance: data.data.provenance },
                ],
              },
            }))
            break
          case 'pane.error':
            setRunError(data.data.error?.message || `Pane ${paneId} error`)
            break
          case 'run.completed':
            setIsRunning(false)
            es.close()
            break
        }
      }

      es.onerror = () => {
        es.close()
        if (isRunning) setIsRunning(false)
      }
    } catch (e) {
      setRunError(e instanceof Error ? e.message : 'Failed to start run')
      setIsRunning(false)
    }
  }, [selectedModels, paneState, sharedPrompt, linkedSettings, preset, createRun, subscribeEvents, isRunning])

  const handleStop = useCallback(() => {
    if (currentRunId && currentRunSecret) {
      cancelRun(currentRunId, currentRunSecret)
    }
    eventSourceRef.current?.close()
    setIsRunning(false)
  }, [currentRunId, currentRunSecret, cancelRun])

  const handleInputChange = (pane: PaneId, value: string) => {
    setPaneState(prev => ({ ...prev, [pane]: { ...prev[pane], input: value } }))
    if (sharedPrompt) {
      setPaneState(prev => ({ ...prev, a: { ...prev.a, input: value }, b: { ...prev.b, input: value } }))
    }
  }

  const handleModelSelect = (pane: PaneId, modelId: string) => {
    setSelectedModels(prev => ({ ...prev, [pane]: modelId }))
  }

  return (
    <div className="compare-page">
      <div className="compare-header">
        <h1>Model Comparison</h1>
        <div className="compare-toggles">
          <label className="toggle">
            <input type="checkbox" checked={linkedSettings} onChange={(e) => setLinkedSettings(e.target.checked)} disabled={isRunning} />
            <span>Linked settings</span>
          </label>
          <label className="toggle">
            <input type="checkbox" checked={sharedPrompt} onChange={(e) => setSharedPrompt(e.target.checked)} disabled={isRunning} />
            <span>Shared prompt</span>
          </label>
        </div>
      </div>

      <div className="compare-grid">
        {PANE_CONFIG.map(pane => (
          <div key={pane.id} className="compare-pane" data-pane-color={pane.color}>
            <div className="pane-header">
              <ModelSelector
                models={models}
                selectedModel={selectedModels[pane.id]}
                onSelect={(model) => handleModelSelect(pane.id, model)}
                disabled={isRunning}
              />
              <span className="pane-label" style={{ color: pane.color }}>{pane.label}</span>
            </div>

            <ConversationHistory
              history={paneState[pane.id].history}
              streamingText={paneState[pane.id].streamingText}
              isRunning={isRunning}
              streamingProvenance="native"
            />

            <PromptBox
              onSubmit={handleSubmit}
              onStop={handleStop}
              isRunning={isRunning}
              disabled={isRunning}
              error={runError}
              value={paneState[pane.id].input}
              onChange={(v) => handleInputChange(pane.id, v)}
              placeholder={sharedPrompt ? (pane.id === 'a' ? 'Shared prompt' : 'Uses shared prompt') : 'Type message...'}
            />

            {paneState[pane.id].diagnostics.length > 0 && (
              <DiagnosticsView
                steps={paneState[pane.id].diagnostics}
                metrics={paneState[pane.id].runMetrics}
                stopReason={paneState[pane.id].stopReason}
                provenance="native"
              />
            )}
          </div>
        ))}

        <RunStatus
          isRunning={isRunning}
          metrics={paneState.a.runMetrics || paneState.b.runMetrics}
          stopReason={paneState.a.stopReason || paneState.b.stopReason}
          onToggleDiagnostics={() => {}}
          showDiagnostics={false}
        />
      </div>
    </div>
  )
}