export function Research() {
  return (
    <div className="research-page">
      <header className="page-header">
        <h1>Research Dashboard</h1>
        <p>Scientific evaluation results across multiple campaigns</p>
      </header>

      <div className="research-grid">
        <section className="research-module">
          <h2>Historical Model Evolution</h2>
          <p>Track model performance across training stages and campaigns.</p>
          <button className="btn btn-secondary" disabled>View Module</button>
        </section>

        <section className="research-module">
          <h2>Public Benchmarks</h2>
          <p>ARC-Easy, HellaSwag (unavailable), PIQA, WinoGrande, and more.</p>
          <button className="btn btn-secondary" disabled>View Module</button>
        </section>

        <section className="research-module">
          <h2>Attention Head Ablation</h2>
          <p>16×10 head grid with statistical significance testing.</p>
          <button className="btn btn-secondary" disabled>View Module</button>
        </section>

        <section className="research-module">
          <h2>Component Ablation</h2>
          <p>Per-layer component removal (attention, MLP, norms, residuals).</p>
          <button className="btn btn-secondary" disabled>View Module</button>
        </section>

        <section className="research-module">
          <h2>Head-Pair Interactions</h2>
          <p>96 selected head pairs with synergy/redundancy metrics.</p>
          <button className="btn btn-secondary" disabled>View Module</button>
        </section>

        <section className="research-module">
          <h2>Activation Patching</h2>
          <p>Causal mediation analysis across layers and positions.</p>
          <button className="btn btn-secondary" disabled>View Module</button>
        </section>

        <section className="research-module">
          <h2>Induction-like Attention</h2>
          <p>Previous-token head detection and copy-score analysis.</p>
          <button className="btn btn-secondary" disabled>View Module</button>
        </section>

        <section className="research-module">
          <h2>Long-Context Evaluation</h2>
          <p>Context scaling from 128 to 2048 tokens with BPB/accuracy.</p>
          <button className="btn btn-secondary" disabled>View Module</button>
        </section>

        <section className="research-module">
          <h2>Inference Configuration Optimization</h2>
          <p>Temperature, top-k, top-p, min-p, repetition sweep grids.</p>
          <button className="btn btn-secondary" disabled>View Module</button>
        </section>

        <section className="research-module">
          <h2>Native vs Assisted Generation</h2>
          <p>Calculator and lookup tool effects on arithmetic and QA.</p>
          <button className="btn btn-secondary" disabled>View Module</button>
        </section>

        <section className="research-module">
          <h2>Representation Analysis (CKA)</h2>
          <p>Centered kernel alignment between model checkpoints.</p>
          <button className="btn btn-secondary" disabled>View Module</button>
        </section>

        <section className="research-module">
          <h2>Weight Drift & Spectral Analysis</h2>
          <p>Singular value spectra and weight change across training.</p>
          <button className="btn btn-secondary" disabled>View Module</button>
        </section>

        <section className="research-module">
          <h2>Numerical Correctness</h2>
          <p>FP32 vs INT8 parity, logit/token/greedy verification.</p>
          <button className="btn btn-secondary" disabled>View Module</button>
        </section>

        <section className="research-module">
          <h2>Computational Efficiency</h2>
          <p>Prefill/decode throughput, KV cache memory, tokens/second.</p>
          <button className="btn btn-secondary" disabled>View Module</button>
        </section>

        <section className="research-module">
          <h2>Experimental Coverage & Methodology</h2>
          <p>Denominators, missingness, failed jobs, limitations disclosure.</p>
          <button className="btn btn-secondary" disabled>View Module</button>
        </section>

        <section className="research-module downloads">
          <h2>Approved Downloads</h2>
          <p>Export aggregate research data in reproducible JSON format.</p>
          <button className="btn btn-primary" disabled>Download Data</button>
        </section>
      </div>

      <div className="research-disclaimer">
        <p><strong>Note:</strong> Research modules are under active development. Data requires owner approval before display. Unapproved drafts are marked clearly.</p>
      </div>
    </div>
  )
}