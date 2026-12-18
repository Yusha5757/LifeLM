interface ModelSelectorProps {
  models: Array<{
    model_id: string
    display_name: string
    status: string
    status_reason: string | null
    runtime_state: string
    is_default: boolean
    parameter_count: number
    context_ceiling: number
  }>
  selectedModel: string
  onSelect: (modelId: string) => void
  disabled: boolean
}

export function ModelSelector({ models, selectedModel, onSelect, disabled }: ModelSelectorProps) {
  return (
    <div className="config-section">
      <h3>Model</h3>
      <select
        value={selectedModel}
        onChange={(e) => onSelect(e.target.value)}
        disabled={disabled}
        aria-label="Select model"
        className="model-select"
      >
        {models.map(model => (
          <option key={model.model_id} value={model.model_id} disabled={model.status !== 'available'}>
            {model.display_name} {model.is_default && '(default)'}
            {model.status !== 'available' && ` — ${model.status_reason || model.status}`}
            {model.runtime_state !== 'cold' && ` (${model.runtime_state})`}
          </option>
        ))}
      </select>
      <p className="config-help">
        {models.filter(m=>m.status==='available').length} of {models.length} models available. Unavailable models are disabled.
      </p>
    </div>
  )
}