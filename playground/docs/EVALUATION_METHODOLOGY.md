# Evaluation Methodology

## Overview

This document describes the scientific evaluation methodology used for LifeLM checkpoints across two campaigns:

1. **Original Campaign** (FCL-01 through FCL-04): Training and evaluation on T4 GPU
2. **Supplementary Campaign**: Final evaluation on Arm CPU deployment target

## Campaign Separation

All metrics are reported with explicit campaign labels. **Do not mix metrics across campaigns.**

| Campaign | Hardware | Purpose |
|----------|----------|---------|
| Original | T4 GPU (16 GB) | Training, ablation, configuration search |
| Supplementary | Arm CPU (Oracle Cloud) | Deployment-target evaluation |

## Metric Definitions

### Accuracy
- **Definition:** Exact-match accuracy on multiple-choice benchmarks
- **Unit:** Fraction 0–1
- **Denominator:** Number of evaluation items
- **Method:** Plain text, no few-shot unless noted

### Bits Per Byte (BPB)
- **Definition:** Cross-entropy loss in bits per byte
- **Unit:** bpb (lower is better)
- **Denominator:** Total bytes in evaluation corpus
- **Method:** Character-level perplexity × 8 / ln(2)

### Negative Log-Likelihood (NLL)
- **Definition:** Average negative log-likelihood per token
- **Unit:** nats per token
- **Denominator:** Total tokens in evaluation corpus
- **Method:** Standard language modeling loss

### Perplexity
- **Definition:** Exponentiated cross-entropy loss
- **Unit:** Perplexity (lower is better)
- **Denominator:** Tokens

## Benchmarks

| Benchmark | Type | Items | Status (Original) | Status (Supplementary) |
|-----------|------|-------|-------------------|------------------------|
| ARC-Easy | Multiple choice | 2376 | Unavailable | Available |
| ARC-Challenge | Multiple choice | 1172 | Unavailable | Unavailable |
| BoolQ | Boolean QA | 3270 | Unavailable | Available |
| PIQA | Physical reasoning | 1838 | Unavailable | Available |
| SIQA | Social reasoning | 1954 | Unavailable | Unavailable |
| WinoGrande | Coreference | 1267 | Unavailable | Available |
| HellaSwag | Commonsense | 10042 | Unavailable | Unavailable |
| LAMBADA | Next-token prediction | 5153 | Unavailable | Unavailable |
| MMLU | Multi-task | 14042 | Unavailable | Unavailable |
| TruthfulQA | Truthfulness | 817 | Unavailable | Unavailable |
| WikiText-2 | Perplexity | 36718 | Unavailable | Available |
| BLIMP | Linguistic | 67000 | Available | Available |

**Note:** ARC-Easy, ARC-Challenge, HellaSwag, LAMBADA, MMLU, TruthfulQA unavailable in original campaign due to publisher redistribution restrictions. Verified original evaluation bytes are local only.

## Campaign Details

### Original Campaign (FCL-01 through FCL-04)

**Hardware:** T4 GPU (16 GB)
**Duration:** ~6 months
**Configurations Tested:** ~2000 inference configurations
**Experiments:** Head ablation, component ablation, configuration optimization, long-context

**Configuration Search Space:**
- Temperature: [0.0, 0.3, 0.5, 0.7, 0.9, 1.0, 1.2]
- Top-k: [null, 10, 50, 100]
- Top-p: [0.9, 0.95, 1.0]
- Repetition penalty: [1.0, 1.05, 1.1, 1.12, 1.15, 1.2]
- No-repeat n-gram: [0, 2, 3, 4]

**Total Configurations Evaluated:** ~2000 per model

### Supplementary Campaign (Final Evaluation)

**Hardware:** Oracle Cloud ARM VM (2 OCPU, 12 GB RAM)
**Purpose:** Deployment-target evaluation
**Models:** 17 evaluated checkpoints
**Benchmarks:** Full suite where available

## Ablation Studies

### Attention Head Ablation
- **Method:** Single-head causal intervention (zero attention output)
- **Scope:** 16 layers × 10 heads = 160 heads
- **Metric:** ΔNLL (change in NLL when head zeroed)
- **Statistical Testing:** Bootstrap 95% CI, Bonferroni correction

### Component Ablation
- **Method:** Per-component zeroing (attention, MLP, norms, residuals)
- **Scope:** 16 layers × 4 components = 64 interventions
- **Metric:** ΔNLL per intervention type

### Head-Pair Interactions
- **Method:** Causal intervention on 96 selected head pairs
- **Selection:** Top attention heads by attribution
- **Metrics:** Synergy (joint > sum), redundancy (joint < sum)

### Activation Patching
- **Method:** Causal mediation analysis
- **Scope:** Layer × position interventions
- **Metric:** Output change when activation patched

### Induction-Like Attention
- **Method:** Previous-token head detection via copy-score
- **Metric:** Copy-score (fraction of previous-token copying)

## Configuration Optimization

### Search Method
- **Method:** Bayesian optimization + grid search
- **Objective:** Weighted combination of benchmark accuracy and BPB
- **Constraints:** Inference time < 60s, memory < 9 GB

### Search Space
| Parameter | Range | Granularity |
|-----------|-------|-------------|
| Temperature | [0.0, 1.2] | 0.1 |
| Top-k | [1, 100] ∪ {null} | logarithmic |
| Top-p | [0.5, 1.0] | 0.05 |
| Min-p | [0.0, 0.3] | 0.05 |
| Repetition penalty | [1.0, 1.5] | 0.02 |
| No-repeat n-gram | [0, 5] | integer |

### Results Format
Each configuration result includes:
- Configuration parameters
- Benchmark metrics (accuracy, BPB, NLL)
- Inference metrics (prefill TPS, decode TPS, latency)
- Resource usage (peak memory, energy)

## Long-Context Evaluation

### Context Lengths Tested
128, 256, 512, 1024, 2048 tokens

### Metrics
- BPB at each context length
- Accuracy on context-dependent tasks
- Prefill/decode throughput scaling
- KV cache memory growth

## Native vs Assisted Generation

### Tool Definitions
- **Calculator:** Exact rational arithmetic (Python decimal)
- **Lookup:** BM25 retrieval from knowledge base

### Evaluation
- **Arithmetic tasks:** Native vs calculator-assisted
- **QA tasks:** Native vs lookup-assisted
- **Metric:** Accuracy difference (assisted - native)

## Representation Analysis (CKA)

### Method
- **CKA:** Centered Kernel Alignment
- **Scope:** Between model checkpoints
- **Layers:** All 16 transformer layers
- **Activations:** Residual stream, attention output, MLP output

### Metric
- **CKA:** Geometry similarity (0 = orthogonal, 1 = identical)
- **Visualization:** 16×16 heatmaps per checkpoint pair

## Weight Drift & Spectral Analysis

### Weight Drift
- **Method:** Cosine distance between checkpoint weights
- **Scope:** All parameter tensors
- **Visualization:** Layer × checkpoint heatmap

### Spectral Analysis
- **Method:** SVD of weight matrices
- **Scope:** Attention projections, MLP weights
- **Metric:** Singular value spectra, condition number
- **Comparison:** Across training checkpoints

## Numerical Correctness

### FP32 vs INT8 Parity
- **Method:** Dynamic INT8 quantization (PyTorch)
- **Verification:** Logit-level, token-level, greedy generation
- **Thresholds:**
  - Max absolute logit diff < 1e-4
  - Greedy token match = 100%
  - First divergence index reported

### Conversion Parity
- **Source:** .pt checkpoints
- **Target:** FP32 safetensors
- **Verification:** Tensor-level, logit-level, greedy generation
- **Tied weights:** Preserved (lm_head = token_embedding)

## Computational Efficiency

### Measured Metrics
| Metric | Unit | Method |
|--------|------|--------|
| Prefill TPS | tokens/sec | Measured on target hardware |
| Decode TPS | tokens/sec | Measured on target hardware |
| Peak Memory | MB | `torch.cuda.max_memory_allocated()` / RSS |
| Latency P50/P99 | seconds | End-to-end generation |
| Energy | kWh | GPU/CPU power × time |

### Hardware Targets
| Hardware | Original | Deployment |
|----------|----------|------------|
| GPU | T4 (16 GB) | — |
| CPU | — | Oracle ARM (2 OCPU) |

## Statistical Rigor

### Confidence Intervals
- **Method:** Bootstrap (1000 resamples)
- **Level:** 95%
- **Reported:** [lower, upper] for all metrics

### Multiple Comparison Correction
- **Method:** Bonferroni (head ablation)
- **FDR:** Benjamini-Hochberg (configuration search)

### Missing Data Handling
- **Unavailable benchmarks:** Reported as `status: "unavailable"` with reason
- **Failed jobs:** Documented in experimental_coverage with `status: "failed"`
- **Missing values:** Reported as `null`, not zero

## Limitations Disclosure

| Limitation | Impact | Disclosed In |
|------------|--------|--------------|
| Small model (99.6M) | Not comparable to large LLMs | methodology_limitations |
| Context 0/864 | Task-dependent context limits | methodology_limitations |
| No preset replacement | Locked default is reproducibility anchor | methodology_limitations |
| HellaSwag unavailable | Redistribution restricted | benchmarks, methodology |
| Failed/unfinished jobs | Documented, not omitted | experimental_coverage |
| T4 GPU ≠ Arm CPU | Hardware mismatch | computational_efficiency |
| Contamination unknown | No deduplication vs train | benchmarks |
| No human ratings | Automatic metrics only | methodology_limitations |
| Tools = app logic | Not model capability | native_vs_assisted |

## Reproducibility

### Artifacts
- All checkpoints: FP32 safetensors with SHA-256
- Conversion: Logit-level + greedy parity verified
- Configuration: Exact parameters logged per experiment
- Random seeds: Fixed per experiment (42 default)

### Data Availability
- **Approved:** manifest.json with `approved: true`
- **Unapproved:** All exports `approved: false`
- **Access:** Owner approval required

### Code Availability
- Inference engine: Included in repository
- Evaluation scripts: Not included (proprietary)
- Conversion tool: Included in `tools/`

## References

- LifeLM Architecture: [transformer.py](../lifelm_v02_week_3/transformer.py)
- Inference Engine: [inference/](../lifelm_v02_week_3/inference/)
- Contract: [contract/](../playground/contract/)
- Research Export: [research/export/](../playground/research/export/)