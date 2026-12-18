interface ConversationHistoryProps {
  history: Array<{ role: 'user' | 'assistant'; text: string; provenance?: string }>
  streamingText: string
  isRunning: boolean
  streamingProvenance: string
}

const PROVENANCE_COLORS: Record<string, string> = {
  native: '#5fd38d',
  calculator: '#6aa7d8',
  lookup: '#d9b45b',
  forced: '#e5736b',
  mixed: '#c49ae8',
}

export function ConversationHistory({ history, streamingText, isRunning, streamingProvenance }: ConversationHistoryProps) {
  const color = PROVENANCE_COLORS[streamingProvenance] || PROVENANCE_COLORS.native

  return (
    <div className="conversation-history" role="log" aria-live="polite" aria-atomic="false">
      {history.map((turn, idx) => (
        <div key={idx} className={`turn ${turn.role}`}>
          <div className="turn-header">
            <span className="turn-role">{turn.role === 'user' ? 'User' : 'Assistant'}</span>
            {turn.provenance && (
              <span className="turn-provenance" style={{ background: PROVENANCE_COLORS[turn.provenance] || '#666' }}>
                {turn.provenance}
              </span>
            )}
          </div>
          <div className="turn-text">{turn.text}</div>
        </div>
      ))}

      {isRunning && streamingText && (
        <div className="turn assistant streaming">
          <div className="turn-header">
            <span className="turn-role">Assistant</span>
            <span className="turn-provenance" style={{ background: color }}>
              {streamingProvenance}
            </span>
            <span className="streaming-indicator" aria-hidden="true">●</span>
          </div>
          <div className="turn-text streaming-text">{streamingText}</div>
        </div>
      )}

      {!history.length && !isRunning && (
        <div className="empty-history">
          <p>Start a conversation by typing a message below.</p>
        </div>
      )}
    </div>
  )
}