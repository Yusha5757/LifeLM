# Reproducibility Guide

> Historical server and artifact-build notes. Follow the [current reproducibility guide](../../docs/reproducibility.md) for released dependencies, tests and published aggregate verification.

## Overview

These procedures were developed for an earlier server and artifact environment. Historical experiment inputs require separate authorization.

## Pinned Dependencies

### Python (Server)
```
torch==2.15.0+cpu
tokenizers==0.23.3
safetensors==0.5.3
numpy==1.26.4
fastapi==0.115.4
uvicorn==0.32.1
pydantic==2.10.4
jsonschema==4.23.0
pytest==8.3.4
```

### Node.js (Frontend)
```json
{
  "react": "^18.2.0",
  "react-dom": "^18.2.0",
  "react-router-dom": "^6.20.0",
  "zustand": "^4.4.0",
  "vite": "^5.0.0",
  "typescript": "^5.3.0"
}
```

### System
- Python 3.11+
- Node.js 20+
- Docker 24+
- Docker Compose v2

## Model Artifacts

### Registry
All models defined in `playground/registry/registry.json` with:
- `artifact.sha256`: FP32 safetensors hash
- `artifact.source_sha256`: Original .pt checkpoint hash
- `artifact.filename`: Safetensors filename

### Conversion Procedure
```bash
# 1. Verify source checkpoint
python tools/inventory_models.py --label final=/path/to/final.pt --out inventory.json

# 2. Convert to FP32 safetensors
python tools/convert_checkpoint.py \
  --label final \
  --src /path/to/final.pt \
  --out ./models \
  --tokenizer ./data/bpe16k/tokenizer.json \
  --source-sha256 <from_inventory> \
  --arch-config '{"vocab_size":16384,"d_model":640,"num_heads":10,"transformer_blocks":16,"context_length":2048}' \
  --verify

# 3. Verify parity
# Output shows tensor/logit/greedy parity checks
```

### Verification Checklist
- [ ] Tensor names match
- [ ] Tensor dtypes match (FP32)
- [ ] Tensor shapes match
- [ ] Tensor values match (bitwise)
- [ ] Tied weights preserved (lm_head = token_embedding)
- [ ] Tokenizer hash matches registry
- [ ] Logit-level parity (max abs diff = 0)
- [ ] Greedy generation parity (100% token match)

## Inference Reproduction

### Locked Configuration
```python
config = {
    "temperature": 0.0,
    "repetition_penalty": 1.12,
    "repetition_window": 64,
    "repetition_scope": "generated",
    "repetition_guard": True,
    "kv_cache_enabled": True,
    "optimized_inference": True,
    "max_new_tokens": 96,
    "eos_stopping": True,
    "seed": 42,
}
```

### Deterministic Generation
```python
from lifelm_v02_week_3.inference.engine import generate_ids
from lifelm_v02_week_3.inference.config import validate_config

config = validate_config({"temperature": 0.0, "seed": 42})
generated_ids, stop_reason = generate_ids(
    model=model,
    prompt_ids=prompt_ids,
    tokenizer=tokenizer,
    seed=42,  # Fixed seed
    **config
)
# Same seed + same config = identical output
```

### Verification
```bash
# Run baseline tests
python -m pytest lifelm_v02_week_3/inference/test_codex_verification.py -v
# Expected: 31 passed, 0 failed

# Run inference tests
python -m pytest lifelm_v02_week_3/inference/test_inference.py -v
# Expected: 93 passed, 15 pre-existing failures
```

## Research Data Reproduction

### Export Pipeline
```bash
python playground/research/export/research_export.py \
  --original "/path/to/LifeLM_FINAL_AUDIT" \
  --supplementary "/path/to/EVALUATION/RESULTS" \
  --output ./research/data \
  --verify
```

### Output Structure
```
research/data/
├── manifest.json           # Manifest with hashes
├── benchmarks.json         # Benchmark results
├── historical_evolution.json
├── configuration_coverage.json
├── head_ablation.json
├── component_ablation.json
├── head_pair_interactions.json
├── activation_patching.json
├── induction_attention.json
├── long_context.json
├── inference_optimization.json
├── native_vs_assisted.json
├── cka.json
├── drift_spectra.json
├── numerical_correctness.json
├── computational_efficiency.json
├── experimental_coverage.json
└── methodology_limitations.json
```

### Verification
```bash
# Verify manifest
python -c "
import json, hashlib
with open('manifest.json') as f:
    m = json.load(f)
for d in m['datasets']:
    with open(d['file'], 'rb') as f:
        h = hashlib.sha256(f.read()).hexdigest()
    assert h == d['sha256'], f'Hash mismatch: {d[\"file\"]}'
print('All hashes verified')
"
```

## Docker Reproducibility

### Build
```bash
# Reproducible build
docker build --no-cache -t lifelm-playground:2026-12-17 .
```

### Verify Image
```bash
# Check layers
docker history lifelm-playground:2026-12-17

# Verify no secrets
docker run --rm lifelm-playground:2026-12-17 find / -name "*.key" -o -name "*.pem" 2>/dev/null
# Should return nothing
```

## CI/CD Reproducibility

### GitHub Actions
```yaml
# .github/workflows/ci.yml
# Runs on every push/PR
# - Lint (ruff, eslint)
# - Type check (mypy, tsc)
# - Unit tests (pytest)
# - Contract tests
# - Frontend build + test
# - Secret scan
```

### Artifact Verification
```bash
# Verify no _fixture in production build
grep -r "_fixture" playground/web/dist/ && echo "FAIL" || echo "PASS"

# Verify VITE_MOCK not set
[ -z "$VITE_MOCK" ] && echo "PASS" || echo "FAIL"

# Verify meta.synthetic=false in production
```

## Hardware Reproducibility

### Target Hardware
| Component | Specification |
|-----------|---------------|
| CPU | Oracle Cloud ARM (2 OCPU, Neoverse N1) |
| Memory | 12 GB RAM |
| Storage | 50 GB block volume |
| Network | 1 Gbps |

### Performance Baselines
| Metric | Target | Tolerance |
|--------|--------|-----------|
| Idle RSS | < 500 MB | ±50 MB |
| 1 Model RSS | < 3 GB | ±0.5 GB |
| 2 Model RSS | < 6 GB | ±1 GB |
| Default gen (96 tok) | < 42s (70% of 60s) | ±5s |
| Prefill TPS (ctx=32) | > 100 tok/s | ±20% |
| Decode TPS | > 8 tok/s | ±30% |

### ARM Parity
```bash
# Compare logits vs x86 reference
python deploy/measure_runtime.py --verify-arm-parity
# Reports: max abs logit diff, first divergence index
```

## Release Artifacts

### Manifest
Each release includes:
- `RELEASE_MANIFEST.json` with:
  - Code git SHA/tag
  - Contract version
  - Registry version + hash
  - Tokenizer hash
  - Per-model artifact SHA-256
  - Research data version + hash
  - Container image tag
  - Dependency lock hash
  - Test/gate summary

### Verification
```bash
# Verify release manifest
python tools/verify_release.py RELEASE_MANIFEST.json
```

## Verification Checklist

Before any release:
- [ ] All tests pass (`make test`)
- [ ] No _fixture in build
- [ ] VITE_MOCK unset
- [ ] meta.synthetic=false
- [ ] Approvals.json exact hash approvals
- [ ] Knowledge approved or disabled
- [ ] Secret scan clean
- [ ] Public data manifest approved
- [ ] Pinned asset hashes unchanged
- [ ] Registry lock revisions match
- [ ] No dev deps in Docker image
- [ ] Legacy tests pass (124 passed, 15 pre-existing failures)

---

*Reproducibility is a core principle. All results must be independently verifiable.*