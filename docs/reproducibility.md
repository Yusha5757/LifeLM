# Reproducibility

Use Python 3.12 and Node 22. Start with [inference](inference.md) for a real published checkpoint and [evaluation](evaluation.md) for the archived aggregates. [CI](../.github/workflows/ci.yml) exercises the Python and JavaScript tests without downloading full-size models.

| Layer | Reproducible input |
| --- | --- |
| Inference | Safetensors weights, BPE tokenizer, pinned HF revision and per-file SHA-256 |
| Browser | Vite and ORT lockfiles, checked manifests, one selected model variant |
| Scientific aggregates | Version-specific Zenodo DOI plus local validation scripts |
| Historical learning | Sanitized commit replay and separate retrospective index and working-tree recoveries |

Keep browser format and model ID fixed for a precision comparison. Record run settings, browser version and artifact identities. For sampled native inference, record the random seed and sampling implementation. The scientific report describes scope and known limitations of the archived data.
