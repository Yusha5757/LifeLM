# Limitations

This document lists all known limitations of the LifeLM Research Playground and the underlying LifeLM model.

## Model Limitations

### Architecture
- **Small model:** 99.6M parameters — not comparable to large LLMs (7B+)
- **Context window:** 2048 tokens maximum (model architecture limit)
- **Vocabulary:** 16,384 tokens (BPE) — smaller than typical 32K-128K
- **Single language:** Primarily English training data

### Training
- **No instruction tuning:** Base model + limited SFT experiments only
- **No RLHF/RLAIF:** No human preference alignment
- **Limited compute:** Training on single T4 GPU (16 GB)
- **No deduplication:** Training data not deduplicated against benchmarks

## Evaluation Limitations

### Benchmark Coverage
| Benchmark | Original Campaign | Supplementary | Reason |
|-----------|-------------------|---------------|--------|
| ARC-Easy | Unavailable | Available | Publisher ZIP restricts redistribution |
| ARC-Challenge | Unavailable | Unavailable | Publisher ZIP restricts redistribution |
| HellaSwag | Unavailable | Unavailable | Publisher ZIP restricts redistribution |
| LAMBADA | Unavailable | Unavailable | Publisher ZIP restricts redistribution |
| MMLU | Unavailable | Unavailable | Publisher ZIP restricts redistribution |
| TruthfulQA | Unavailable | Unavailable | Publisher ZIP restricts redistribution |

**Impact:** Original campaign benchmark results incomplete. Supplementary campaign has better coverage.

### Failed/Unfinished Jobs
- Documented in `experimental_coverage` with `status: "failed"` or `"deferred"`
- Not omitted — explicitly documented
- Counts included in experimental coverage statistics

### Context Limitations
- **Effective context:** 2048 tokens (model architecture)
- **Practical context:** 0/864 tokens depending on task
- **Generation limit:** 160 tokens max (public mode)

## Deployment Limitations

### Hardware Mismatch
| Aspect | Original (T4 GPU) | Deployment (Arm CPU) |
|--------|-------------------|----------------------|
| Hardware | NVIDIA T4 16GB | Oracle ARM (2 OCPU, 12 GB) |
| Precision | FP32 / FP16 | FP32 only (no GPU) |
| Throughput | ~50 tok/s decode | ~10-15 tok/s decode |
| Memory | 16 GB VRAM | 12 GB system RAM |

**Impact:** T4 GPU results do not transfer to Arm CPU deployment. Performance metrics from original campaign not representative of deployed performance.

### Model Availability
- **17 evaluated checkpoints** in registry
- **Statuses:** `available`, `unverified`, `unavailable_not_provisioned`, etc.
- **Default model:** `final` (FCL-03 Final)
- **Legacy aliases:** `fcl03_final` → `final`, `fcl03_s075` → `s075`

## Configuration Limitations

### Locked Defaults (Not Optimal)
The locked production defaults are a **reproducibility anchor**, not a recommendation:

| Parameter | Locked Value | Note |
|-----------|--------------|------|
| Temperature | 0.0 | Greedy only |
| Repetition penalty | 1.12 | Production anchor |
| Repetition guard | true | Cannot be disabled in public |
| Max new tokens | 96 | Conservative limit |

### No Preset Replacement
- No inference preset is promoted as "optimal"
- Locked default is a **reproducibility anchor**, not a recommendation
- Users should experiment with presets for their use case

### Inert Controls
Some controls are inert depending on other settings:
- Top-k/Top-p/Min-p inert when `temperature = 0`
- Repetition window inert when `repetition_penalty = 1.0`
- Lookup controls inert when `lookup_enabled = false`

## Tool Limitations

### Calculator
- **Exact rational arithmetic** only (Python `decimal` + `fractions`)
- **No symbolic math** (no sympy)
- **No units/physical constants** beyond basic math
- **Decimal precision:** 34 digits default (configurable)

### Lookup
- **Knowledge base:** Embedded markdown documents only
- **Retrieval:** BM25 only (no dense/vector retrieval)
- **No web search:** Strictly local knowledge base
- **Abstention:** Mandatory when evidence insufficient

## Privacy & Security Limitations

### Data Retention
- **Run data:** Retained ≤120s after terminal event
- **Prompt logging:** Never logged server-side
- **IP addresses:** Salted HMAC only, never stored raw

### Rate Limiting
- Per-IP limits apply (configurable)
- No account-based quotas
- No priority tiers

## Known Issues

### Frontend
- **No MSW integration** for mock testing (VITE_MOCK defined but not implemented)
- **Research dashboard** placeholder — data exported but UI not fully implemented
- **Prompt/tokenizer tools** not yet implemented (UI only)

### Backend
- **RealRuntime** not fully tested with real weights (no weights in CI)
- **Pool concurrency** not stress-tested (2 model limit)
- **SSE reconnection** not tested under network failure

### Deployment
- **Oracle Cloud Only:** Provisioning scripts specific to Oracle ARM
- **No multi-region:** Single-region deployment
- **No auto-scaling:** Fixed capacity

---

## What This Is NOT

- **Not a chatbot:** No conversation memory persistence across sessions
- **Not a fact-checker:** No factuality guarantee
- **Not a code generator:** Limited code capabilities
- **Not multilingual:** English only
- **Not a reasoning engine:** Limited reasoning capabilities
- **Not a replacement for:** GPT-4, Claude, Llama-3, etc.

---

## Guardrails Summary

1. **Metrics not interchangeable** — Accuracy vs BPB vs NLL measure different things
2. **Context 0/864** — Task-dependent effective context
3. **No preset replacement** — Locked default ≠ recommendation
4. **HellaSwag unavailable** — In both campaigns
4. **Failed/unfinished jobs** — Documented, not omitted
5. **T4 GPU ≠ Arm CPU** — Results not transferable
6. **Contamination unknown** — No deduplication performed
7. **No human ratings** — Automatic metrics only
8. **Tools = application logic** — Calculator/lookup are app features, not model intelligence

---

*See [EVALUATION_METHODOLOGY.md](EVALUATION_METHODOLOGY.md) for complete methodology and [RUNBOOK.md](RUNBOOK.md) for operational limits.*