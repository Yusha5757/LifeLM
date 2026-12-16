import { useState, useCallback, useEffect, useRef } from 'react'
import { useRunStore } from '../hooks/useRunStore'
import { useModelsStore } from '../hooks/useModelsStore'
import { useConfigStore } from '../hooks/useConfigStore'
import { PromptBox } from '../components/PromptBox'
import { ModelSelector } from '../components/ModelSelector'
import { ConfigPanel } from '../components/ConfigPanel'
import { ConversationHistory } from '../components/ConversationHistory'
import { DiagnosticsView } from '../components/DiagnosticsView'
import { RunStatus } from '../components/RunStatus'

export function Playground() {
  const {
    currentRunId,
    currentRunSecret,
    createRun,
    cancelRun,
    subscribeEvents,
  } = useRunStore()

  const { models, loadModels } = useModelsStore()
  const { config, updateConfig, resetConfig, exportConfig, importConfig, preset, setPreset, presets } = useConfigStore()

  const [selectedModel, setSelectedModel] = useState('final')
  const [history, setHistory] = useState<Array<{ role: 'user' | 'assistant'; text: string; provenance?: string }>>([])
  const [isRunning, setIsRunning] = useState(false)
  const [runError, setRunError] = useState<string | null>(null)
  const [diagnostics, setDiagnostics] = useState<Record<string, unknown>[]>([])
  const [showDiagnostics, setShowDiagnostics] = useState(false)
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [streamingText, setStreamingText] = useState('')
  const [runMetrics, setRunMetrics] = useState<Record<string, unknown> | null>(null)
  const [stopReason, setStopReason] = useState<string | null>(null)
  const eventSourceRef = useRef<EventSource | null>(null)

  useEffect(() => {
    loadModels()
  }, [loadModels])

  const handleSubmit = useCallback(async (input: string) => {
    if (!input.trim() || isRunning) return

    setRunError(null)
    setStreamingText('')
    setDiagnostics([])
    setRunMetrics(null)
    setStopReason(null)
    setIsRunning(true)

    const model = useModelsStore.getState().models.find(m => m.model_id === selectedModel)
    if (!model) {
      setRunError('Model not found')
      setIsRunning(false)
      return
    }

    const effectiveConfig = useConfigStore.getState().config
    const panes = [{
      pane_id: 'a' as const,
      model_id: model.model_id,
      preset: useConfigStore.getState().preset ?? undefined,
      config: effectiveConfig,
      input,
      history,
    }]

    try {
      const { run_id, run_secret } = await createRun({
        contract_version: '1.0.0',
        client_request_id: crypto.randomUUID(),
        mode: 'single',
        panes,
      })

      const es = subscribeEvents(run_id, run_secret)
      eventSourceRef.current = es

      es.onmessage = (event) => {
        const data = JSON.parse(event.data)
        handleEvent(data)
      }

      es.onerror = () => {
        es.close()
        if (isRunning) setIsRunning(false)
      }
    } catch (e) {
      setRunError(e instanceof Error ? e.message : 'Failed to start run')
      setIsRunning(false)
    }
  }, [selectedModel, history, createRun, subscribeEvents, isRunning])

  const handleEvent = (event: { event: string; data: any; seq?: number }) => {
    switch (event.event) {
      case 'pane.delta':
        setStreamingText(prev => {
          const newText = prev.slice(0, event.data.replace_from) + event.data.text
          return newText
        })
        break
      case 'pane.diagnostic':
        setDiagnostics(prev => [...prev, event.data])
        break
      case 'pane.completed':
        setStreamingText(event.data.final_text)
        setRunMetrics(event.data.metrics)
        setStopReason(event.data.stop_reason)
        setHistory(prev => [...prev, { role: 'user', text: event.data.replay?.input || '' }, { role: 'assistant', text: event.data.final_text, provenance: event.data.provenance }])
        setIsRunning(false)
        eventSourceRef.current?.close()
        break
      case 'pane.error':
        setRunError(event.data.error?.message || 'Generation error')
        setIsRunning(false)
        eventSourceRef.current?.close()
        break
      case 'run.completed':
        setIsRunning(false)
        eventSourceRef.current?.close()
        break
    }
  }

  const handleStop = useCallback(() => {
    if (currentRunId && currentRunSecret) {
      cancelRun(currentRunId, currentRunSecret)
    }
    eventSourceRef.current?.close()
    setIsRunning(false)
  }, [currentRunId, currentRunSecret, cancelRun])

  const handleConfigChange = useCallback((key: string, value: unknown) => {
    updateConfig({ [key]: value })
  }, [updateConfig])

  const handleExport = useCallback(() => {
    const blob = new Blob([exportConfig()], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `lifelm-config-${Date.now()}.json`
    a.click()
    URL.revokeObjectURL(url)
  }, [exportConfig])

  const handleImport = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = (event) => {
      try {
        const config = JSON.parse(event.target?.result as string)
        importConfig(config)
      } catch {
        alert('Invalid config file')
      }
    }
    reader.readAsText(file)
  }, [importConfig])

  const handleReset = useCallback(() => {
    resetConfig()
  }, [resetConfig])

  return (
    <div className="playground-page">
      <div className="playground-grid">
        <div className="playground-left">
          <ConversationHistory
            history={history}
            streamingText={streamingText}
            isRunning={isRunning}
            streamingProvenance="native"
          />

          <PromptBox
            onSubmit={handleSubmit}
            onStop={handleStop}
            isRunning={isRunning}
            disabled={isRunning}
            error={runError}
          />
        </div>

        <aside className="playground-right">
          <ModelSelector
            models={models}
            selectedModel={selectedModel}
            onSelect={setSelectedModel}
            disabled={isRunning}
          />

          <ConfigPanel
            config={config}
            preset={preset}
            presets={presets}
            onConfigChange={handleConfigChange}
            onPresetChange={setPreset}
            onReset={handleReset}
            onExport={handleExport}
            onImport={handleImport}
            showAdvanced={showAdvanced}
            onToggleAdvanced={() => setShowAdvanced(!showAdvanced)}
            disabled={isRunning}
          />

          {showDiagnostics && diagnostics.length > 0 && (
            <DiagnosticsView
              steps={diagnostics}
              metrics={runMetrics}
              stopReason={stopReason}
              provenance="native"
            />
          )}
        </aside>
      </div>

      <RunStatus
        isRunning={isRunning}
        metrics={runMetrics}
        stopReason={stopReason}
        onToggleDiagnostics={() => setShowDiagnostics(!showDiagnostics)}
        showDiagnostics={showDiagnostics}
      />
    </div>
  )
}