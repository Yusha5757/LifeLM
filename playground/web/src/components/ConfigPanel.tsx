import { useConfigStore } from '../hooks/useConfigStore'

interface ConfigPanelProps {
  config: Record<string, unknown>
  preset: string | null
  presets: Record<string, { label: string; description: string; overrides: Record<string, unknown>; resolved: Record<string, unknown>; differs_from_default: string[]; guard_enabled: boolean }>
  onConfigChange: (key: string, value: unknown) => void
  onPresetChange: (presetId: string | null) => void
  onReset: () => void
  onExport: () => void
  onImport: (e: React.ChangeEvent<HTMLInputElement>) => void
  showAdvanced: boolean
  onToggleAdvanced: () => void
  disabled: boolean
}

const BASIC_GROUPS = ['sampling', 'generation', 'stopping', 'prompt', 'model']
const ADVANCED_GROUPS = ['repetition', 'diagnostics', 'logits', 'experimental']

export function ConfigPanel({
  config,
  preset,
  presets,
  onConfigChange,
  onPresetChange,
  onReset,
  onExport,
  onImport,
  showAdvanced,
  onToggleAdvanced,
  disabled,
}: ConfigPanelProps) {
  const exposure = useConfigStore.getState().exposure

  const renderGroup = (group: string, isAdvanced: boolean) => {
    const fields = Object.entries(exposure)
      .filter(([, info]: [string, any]) => info.group === group)
      .map(([key, info]: [string, any]) => {
        const fieldConfig = config[key]
        const isInert = info.inert_when && Object.entries(info.inert_when).some(
          ([k, v]) => config[k] === v
        )
        const disabledField = disabled || isInert

        if (info.class === 'display_only' || info.class === 'hidden_operator' || info.class === 'hidden_private') {
          return null
        }

        const value = fieldConfig ?? info.default

        switch (info.type) {
          case 'float':
            return (
              <div key={key} className="config-field" style={{ opacity: isInert ? 0.5 : 1 }}>
                <label htmlFor={key}>
                  {info.label} {info.units && <span className="units">({info.units})</span>}
                  {info.class === 'experimental' && <span className="tag experimental">EXP</span>}
                </label>
                <input
                  type="number"
                  id={key}
                  value={value}
                  onChange={(e) => onConfigChange(key, parseFloat(e.target.value))}
                  disabled={disabledField}
                  min={info.public_min}
                  max={info.public_max}
                  step={info.public_min !== null && info.public_max !== null ? 0.01 : 'any'}
                  aria-describedby={`${key}-help`}
                />
                <p id={`${key}-help`} className="config-help">{info.help}</p>
              </div>
            )
          case 'integer':
            return (
              <div key={key} className="config-field" style={{ opacity: isInert ? 0.5 : 1 }}>
                <label htmlFor={key}>
                  {info.label} {info.units && <span className="units">({info.units})</span>}
                  {info.class === 'experimental' && <span className="tag experimental">EXP</span>}
                </label>
                <input
                  type="number"
                  id={key}
                  value={value}
                  onChange={(e) => onConfigChange(key, parseInt(e.target.value, 10))}
                  disabled={disabledField}
                  min={info.public_min}
                  max={info.public_max}
                  aria-describedby={`${key}-help`}
                />
                <p id={`${key}-help`} className="config-help">{info.help}</p>
              </div>
            )
          case 'boolean':
            return (
              <div key={key} className="config-field config-field-boolean" style={{ opacity: isInert ? 0.5 : 1 }}>
                <label htmlFor={key} style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <input
                    type="checkbox"
                    id={key}
                    checked={value}
                    onChange={(e) => onConfigChange(key, e.target.checked)}
                    disabled={disabledField}
                  />
                  <span>{info.label}</span>
                  {info.class === 'experimental' && <span className="tag experimental">EXP</span>}
                </label>
                <p id={`${key}-help`} className="config-help">{info.help}</p>
              </div>
            )
          case 'string':
            if (info.enum) {
              return (
                <div key={key} className="config-field" style={{ opacity: isInert ? 0.5 : 1 }}>
                  <label htmlFor={key}>
                    {info.label} {info.class === 'experimental' && <span className="tag experimental">EXP</span>}
                  </label>
                  <select
                    id={key}
                    value={value}
                    onChange={(e) => onConfigChange(key, e.target.value)}
                    disabled={disabledField}
                    aria-describedby={`${key}-help`}
                  >
                    {info.enum.map((opt: string) => (
                      <option key={opt} value={opt}>{opt}</option>
                    ))}
                  </select>
                  <p id={`${key}-help`} className="config-help">{info.help}</p>
                </div>
              )
            }
            return (
              <div key={key} className="config-field" style={{ opacity: isInert ? 0.5 : 1 }}>
                <label htmlFor={key}>
                  {info.label} {info.class === 'experimental' && <span className="tag experimental">EXP</span>}
                </label>
                <input
                  type="text"
                  id={key}
                  value={value}
                  onChange={(e) => onConfigChange(key, e.target.value)}
                  disabled={disabledField}
                  aria-describedby={`${key}-help`}
                />
                <p id={`${key}-help`} className="config-help">{info.help}</p>
              </div>
            )
          default:
            return null
        }
      }).filter(Boolean)

    if (fields.length === 0) return null

    return (
      <fieldset className={`config-group ${isAdvanced ? 'advanced' : ''}`}>
        <legend>{group.charAt(0).toUpperCase() + group.slice(1)}</legend>
        {fields}
      </fieldset>
    )
  }

  return (
    <div className="config-panel">
      <div className="config-header">
        <h2>Configuration</h2>
        <div className="config-presets">
          <select
            value={preset || ''}
            onChange={(e) => onPresetChange(e.target.value || null)}
            disabled={disabled}
            aria-label="Select preset"
          >
            <option value="">Custom</option>
            {Object.entries(presets).map(([id, p]) => (
              <option key={id} value={id}>{p.label}</option>
            ))}
          </select>
        </div>
      </div>

      <div className="config-actions">
        <button className="btn btn-secondary" onClick={onExport} disabled={disabled}>Export</button>
        <input type="file" accept=".json" onChange={onImport} style={{ display: 'none' }} id="config-import" ref={(el) => { if (el) (window as Window & { importConfigRef?: HTMLInputElement }).importConfigRef = el }} />
        <button className="btn btn-secondary" onClick={() => (window as Window & { importConfigRef?: HTMLInputElement }).importConfigRef?.click()} disabled={disabled}>Import</button>
        <button className="btn btn-secondary" onClick={onReset} disabled={disabled}>Reset</button>
      </div>

      <div className="config-groups">
        {BASIC_GROUPS.map(g => renderGroup(g, false))}
        {showAdvanced && ADVANCED_GROUPS.map(g => renderGroup(g, true))}
      </div>

      <button className="btn btn-link" onClick={onToggleAdvanced} disabled={disabled}>
        {showAdvanced ? 'Hide advanced' : 'Show advanced'}
      </button>
    </div>
  )
}