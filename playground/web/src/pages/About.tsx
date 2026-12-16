import { useMetaStore } from '../hooks/useMetaStore'

export function About() {
  const { meta } = useMetaStore()

  return (
    <div className="about-page">
      <header className="page-header">
        <h1>About LifeLM Playground</h1>
      </header>

      <section>
        <h2>What is LifeLM?</h2>
        <p>
          LifeLM is an independently developed and trained language model with 99.6M parameters
          (16 Transformer blocks, 640-dimensional embeddings, 10 attention heads per block).
          It uses RoPE positional encoding, RMSNorm, and SwiGLU activations.
        </p>
        <p>
          This playground provides interactive access to evaluated checkpoints from multiple
          training campaigns, enabling scientific exploration of model behavior, ablation studies,
          and configuration optimization.
        </p>
      </section>

      <section>
        <h2>Current Status</h2>
        <dl>
          {meta && (
            <>
              <dt>Contract Version</dt>
              <dd>{meta.contract_version}</dd>
              <dt>App Version</dt>
              <dd>{meta.app_version}</dd>
              <dt>Mode</dt>
              <dd>{meta.mode} ({meta.env})</dd>
              <dt>Synthetic</dt>
              <dd>{meta.synthetic ? 'Yes (mock data only)' : 'No (real inference)'}</dd>
              <dt>Maintenance</dt>
              <dd>{meta.maintenance ? 'Yes' : 'No'}</dd>
              <dt>Hardware</dt>
              <dd>{meta.hardware_id}</dd>
            </>
          )}
        </dl>
      </section>

      <section id="features">
        <h2>Features</h2>
        <ul>
          <li><strong>Live generation:</strong> Streaming token-by-token output with SSE</li>
          <li><strong>Historical model selection:</strong> 17 evaluated checkpoints across campaigns</li>
          <li><strong>Side-by-side comparison:</strong> Two panes with independent or linked configurations</li>
          <li><strong>Schema-driven controls:</strong> All inference parameters exposed with help and bounds</li>
          <li><strong>Advanced inference settings:</strong> Sampling, repetition, stopping, logit controls</li>
          <li><strong>Prompt controls:</strong> Chat, few-shot, raw continuation modes</li>
          <li><strong>Repetition experiments:</strong> Guard, penalties, n-gram constraints</li>
          <li><strong>Diagnostic mode:</strong> Token probabilities, entropy, top-k per step</li>
          <li><strong>Config import/export:</strong> Portable lifelm-config/1 format</li>
          <li><strong>Generation cancellation:</strong> In-flight stop with cleanup</li>
          <li><strong>Token & performance diagnostics:</strong> Perf metrics, repetition fraction</li>
          <li><strong>Research navigation:</strong> Link to ablation, benchmark, and interpretability results</li>
        </ul>
      </section>

      <section id="privacy">
        <h2>Privacy</h2>
        <ul>
          <li>No accounts or authentication required</li>
          <li>Prompts are never logged server-side</li>
          <li>Per-IP rate limiting uses salted HMAC (IP never stored)</li>
          <li>Run data retained ≤120s after completion</li>
          <li>Conversation history stored only in browser (localStorage)</li>
        </ul>
      </section>

      <section id="limits">
        <h2>Limits</h2>
        <ul>
          <li>Max 2 concurrent panes (compare mode)</li>
          <li>Max 160 tokens per generation</li>
          <li>60 second generation deadline</li>
          <li>Queue limit: 8 pending, 1 active per IP</li>
          <li>Daily run cap applies in public mode</li>
        </ul>
      </section>

      <section>
        <h2>Links</h2>
        <ul>
          <li><a href="https://github.com/lifelm/playground" target="_blank" rel="noopener">GitHub Repository</a></li>
          <li><a href="https://huggingface.co/yusha77/lifelm-final-scientific-evaluation" target="_blank" rel="noopener">Hugging Face Models</a></li>
          <li><a href="/research">Research Dashboard</a></li>
        </ul>
      </section>
    </div>
  )
}