import { useEffect, useState } from 'react'
import { useModelsStore } from '../hooks/useModelsStore'

export function Models() {
  const { models, loadModels } = useModelsStore()
  const [filter, setFilter] = useState('')

  useEffect(() => {
    loadModels()
  }, [loadModels])

  const filteredModels = models.filter(m =>
    m.display_name.toLowerCase().includes(filter.toLowerCase()) ||
    m.model_id.toLowerCase().includes(filter.toLowerCase()) ||
    m.family.toLowerCase().includes(filter.toLowerCase())
  )

  const statusColors: Record<string, string> = {
    available: '#5fd38d',
    unavailable_not_provisioned: '#d9b45b',
    unavailable_not_approved: '#d9b45b',
    unavailable_not_recovered: '#6aa7d8',
    catalog_only: '#93a199',
  }

  return (
    <div className="models-page">
      <header className="page-header">
        <h1>Models</h1>
        <input
          type="search"
          placeholder="Filter models..."
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          className="filter-input"
          aria-label="Filter models"
        />
      </header>

      <div className="models-grid">
        {filteredModels.map(model => (
          <article key={model.model_id} className="model-card">
            <div className="model-card-header">
              <h2>{model.display_name}</h2>
              <span className={`status-badge ${model.status}`} style={{ background: statusColors[model.status] || '#666' }}>
                {model.status.replace(/_/g, ' ')}
              </span>
            </div>

            <dl className="model-meta">
              <dt>ID</dt>
              <dd>{model.model_id}</dd>
              <dt>Family</dt>
              <dd>{model.family}</dd>
              <dt>Stage</dt>
              <dd>{model.stage}</dd>
              <dt>Parameters</dt>
              <dd>{model.parameter_count.toLocaleString()}</dd>
              <dt>Context</dt>
              <dd>{model.context_ceiling} tokens</dd>
              <dt>Precision</dt>
              <dd>{model.precision.toUpperCase()}</dd>
              <dt>Runtime</dt>
              <dd>{model.runtime_state}</dd>
            </dl>

            {model.status_reason && (
              <p className="model-status-reason">{model.status_reason}</p>
            )}

            <div className="model-capabilities">
              <h4>Capabilities</h4>
              <ul>
                {Object.entries(model.capabilities).map(([key, value]) => (
                  <li key={key} className={value ? 'enabled' : 'disabled'}>
                    {key.replace(/_/g, ' ')}
                  </li>
                ))}
              </ul>
            </div>

            <div className="model-research">
              <h4>Research</h4>
              <ul>
                {Object.entries(model.research).map(([key, value]) => (
                  <li key={key} className={value ? 'enabled' : 'disabled'}>
                    {key.replace(/_/g, ' ')}
                  </li>
                ))}
              </ul>
            </div>
          </article>
        ))}
      </div>

      {filteredModels.length === 0 && (
        <div className="empty-state">
          <p>No models match your filter.</p>
        </div>
      )}
    </div>
  )
}