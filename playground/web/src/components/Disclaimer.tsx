import { useMetaStore } from '../hooks/useMetaStore'

export function Disclaimer() {
  const { meta } = useMetaStore()

  if (!meta) return null

  return (
    <div className="disclaimer-banner" role="region" aria-label="Disclaimer">
      <details>
        <summary>
          <span className="disclaimer-icon" aria-hidden="true">ℹ</span>
          <span>Disclaimer</span>
        </summary>
        <div className="disclaimer-content">
          <p><strong>LifeLM</strong> is an independent research language model. This playground provides access to evaluated checkpoints for scientific exploration.</p>
          <ul>
            <li><strong>No factuality guarantee:</strong> Model outputs are not verified for accuracy.</li>
            <li><strong>Research context:</strong> Benchmarks and diagnostics reflect specific experimental conditions; see Research for methodology.</li>
            <li><strong>Privacy:</strong> No accounts. Prompts are not logged. Browser-only history. See <a href="/about#privacy">Privacy</a>.</li>
            <li><strong>Rate limits:</strong> Per-IP limits apply. See <a href="/about#limits">Limits</a>.</li>
          </ul>
        </div>
      </details>
    </div>
  )
}