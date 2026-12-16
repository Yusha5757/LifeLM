import { useQueueState } from '../hooks/useRunStore'

export function QueueIndicator() {
  const queue = useQueueState()

  if (!queue) return null

  const isFull = queue.active >= queue.active_max && queue.queued >= queue.queue_max

  return (
    <div className={`queue-indicator ${queue.maintenance ? 'maintenance' : ''} ${isFull ? 'full' : ''}`} role="status" aria-live="polite">
      <span className="queue-dot" aria-hidden="true" />
      <span className="queue-text">
        {queue.maintenance ? 'Maintenance' : queue.active > 0 ? `Running: ${queue.active}` : queue.queued > 0 ? `Queued: ${queue.queued}` : 'Idle'}
      </span>
    </div>
  )
}