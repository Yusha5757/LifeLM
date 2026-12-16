interface DiagnosticStep {
  token_text?: string
  token_id?: number
  provenance?: string
  top_1_prob?: number
  entropy?: number
  [key: string]: unknown
}

interface DiagnosticsViewProps {
  steps: DiagnosticStep[]
  metrics: Record<string, unknown> | null
  stopReason: string | null
  provenance?: string
}

export function DiagnosticsView({ steps, metrics, stopReason, provenance }: DiagnosticsViewProps) {
  if (steps.length === 0 && !metrics) return null

  const prov = provenance || 'native'

  return (
    <details className="diagnostics-panel" open>
      <summary>Diagnostics ({steps.length} steps)</summary>
      <div className="diagnostics-content">
        {metrics && (
          <div className="diagnostics-metrics">
            <h4>Metrics</h4>
            <dl>
              {Object.entries(metrics).map(([key, value]) => (
                <div key={key} className="metric-row">
                  <dt>{key.replace(/_/g, ' ')}</dt>
                  <dd>{typeof value === 'number' ? value.toLocaleString() : String(value)}</dd>
                </div>
              ))}
            </dl>
          </div>
        )}

        {stopReason && (
          <div className="diagnostics-stop-reason">
            <strong>Stop reason:</strong> {stopReason}
          </div>
        )}

        {steps.length > 0 && (
          <div className="diagnostics-steps">
            <h4>Sampling steps ({steps.length}) - {prov}</h4>
            <div className="steps-table">
              <table>
                <thead>
                  <tr>
                    <th>Step</th>
                    <th>Token</th>
                    <th>Provenance</th>
                    <th>Top-1 prob</th>
                    <th>Entropy</th>
                  </tr>
                </thead>
                <tbody>
                  {steps.slice(0, 20).map((step, idx) => (
                    <tr key={idx}>
                      <td>{idx + 1}</td>
                      <td>{step.token_text || step.token_id || '—'}</td>
                      <td>{step.provenance || prov}</td>
                      <td>{step.top_1_prob ? (step.top_1_prob * 100).toFixed(1) + '%' : '—'}</td>
                      <td>{step.entropy !== undefined ? Number(step.entropy).toFixed(3) : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {steps.length > 20 && <p className="truncated-notice">Showing first 20 of {steps.length} steps</p>}
            </div>
          </div>
        )}
      </div>
    </details>
  )
}