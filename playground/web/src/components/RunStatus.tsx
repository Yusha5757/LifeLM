interface RunStatusProps {
  isRunning: boolean
  metrics: {
    generated_tokens?: number
    counts?: { generated_tokens?: number }
    total_ms?: number
    decode_tokens_per_s?: number
  } | null
  stopReason: string | null
  onToggleDiagnostics: () => void
  showDiagnostics: boolean
}

export function RunStatus({ isRunning, metrics, stopReason, onToggleDiagnostics, showDiagnostics }: RunStatusProps) {
  return (
    <footer className="run-status-bar" role="status" aria-live="polite">
      <div className="run-status-left">
        {isRunning ? (
          <span className="status-badge running">● Generating…</span>
        ) : stopReason ? (
          <span className={`status-badge ${stopReason === 'eos' ? 'completed' : stopReason === 'cancelled' ? 'cancelled' : 'error'}`}>
            {stopReason === 'eos' ? 'Completed' : stopReason === 'cancelled' ? 'Stopped' : 'Error'}
          </span>
        ) : (
          <span className="status-badge idle">Ready</span>
        )}
      </div>

      <div className="run-status-center">
        {metrics && (
          <>
            <span className="metric">Tokens: {metrics.generated_tokens || metrics.counts?.generated_tokens || 0}</span>
            <span className="metric">Time: {((metrics.total_ms || 0) / 1000).toFixed(2)}s</span>
            <span className="metric">T/s: {metrics.decode_tokens_per_s ? metrics.decode_tokens_per_s.toFixed(1) : '—'}</span>
          </>
        )}
      </div>

      <div className="run-status-right">
        <button className="btn btn-link" onClick={onToggleDiagnostics}>
          {showDiagnostics ? 'Hide diagnostics' : 'Show diagnostics'}
        </button>
      </div>
    </footer>
  )
}