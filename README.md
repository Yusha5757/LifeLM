# LifeLM

**A 99.6-million-parameter language model trained from scratch, from character counts to causal interventions and browser inference.**

Developed by **Yusha Ali** as an independent engineering and research project.

[Model weights and tokenizer](https://huggingface.co/Yusha7878/LifeLM) · [Research report and supplements](https://doi.org/10.5281/zenodo.25364437) · [Learning journey](docs/learning-journey.md) · [Inference quickstart](docs/inference.md)

## From First Principles to LifeLM

```mermaid
flowchart LR
  A["Probability and character counts"] --> B["Scikit-learn classifier"]
  B --> C["NumPy attention"]
  C --> D["PyTorch character MLP"]
  D --> E["BPE and trainable causal attention"]
  E --> F["Multi-head decoder and scaling"]
  F --> G["Pretraining and post-training"]
  G --> H["Causal interventions and evaluation"]
  G --> I["ONNX and browser generation"]
  H --> J["Research report"]
  I --> K["Playground and checkpoint comparison"]
```

| Phase | Concepts | Capability and boundary | Implementation |
| --- | --- | --- | --- |
| v0.1 Week 1 | Unigram counts and conditional bigrams | Samples characters from observed frequencies with one-character context | [N-grams](legacy/education/src/ngram.py) |
| v0.1 Week 2 | Sparse one-hot features and logistic regression | Learns next-character probabilities from a fixed window | [Scikit-learn model](legacy/education/src/sklearn_lm.py) |
| v0.1 Week 3 | Dot products, masking and attention weights | Demonstrates causal aggregation in NumPy using forward computations | [Attention lab](legacy/education/src/attention.py) |
| v0.2 Week 1 | Embeddings, cross-entropy and autograd | Trains a character MLP with fixed context and autoregressive sampling | [Character model](legacy/education/lifelm_v02/model.py) |
| v0.2 Week 2 | Byte-level BPE and learned Q/K/V | Trains one masked attention head end to end | [Single-head model](legacy/education/lifelm_v02/single_head_lm.py) |
| v0.2 Week 3 and scaling | Multi-head attention, pre-normalization and residual blocks | Builds a decoder, then scales to the final 16-block model | [Recovered Week 3](legacy/education/lifelm_v02_week_3/) · [Current model](lifelm_v02_week_3/transformer.py) |

## Architecture and checkpoints

| Property | Value |
| --- | --- |
| Parameters | 99,631,744 |
| Transformer blocks | 16 |
| Attention heads | 10 per block, 160 total |
| Model and head widths | 640 and 64 |
| Vocabulary and context | 16,384 byte-level BPE tokens and 2,048 tokens |
| Decoder | Causal self-attention, RoPE, RMSNorm, SwiGLU, untied output projection |
| Checkpoints | 17 historical entries, with FCL03 Final as the default |
| Browser formats | FP32, FP16, INT8 and INT4 weight storage, 68 variants in total |

The browser uses ONNX Runtime Web and computes in FP32. Reduced-storage formats lower download size, with output differences possible. See the [architecture](docs/architecture.md) and [checkpoint catalog](docs/checkpoints.md).

## Run one checkpoint

With Python 3.12 from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-inference.txt
python -m tools.public_inference --prompt "The next number after two is" --tokens 12
```

The command fetches one Safetensors checkpoint and its tokenizer from an immutable Hugging Face revision, checks both SHA-256 hashes, and runs greedy CPU inference. See [inference and the browser build](docs/inference.md), [training](docs/training.md), [evaluation](docs/evaluation.md), and [reproducibility](docs/reproducibility.md).

## Scientific findings

The independent [technical report](https://doi.org/10.5281/zenodo.25364437) compares 17 checkpoints across two evaluation campaigns. Saved metadata reconciled **31,446 completed experimental jobs** and **578,759 recorded observations**. The supplementary attention-head intervention design contains **61,440 cases** on the selected checkpoint. These counts describe different units of work.

- Head and component interventions had task- and prompt-dependent effects. The report evaluates ablation, activation patching, head interactions, representation similarity and parameter drift.
- Clean context improved candidate likelihood margins across the reported clean cells. The recorded decoding subset had **0 strict exact matches in 864 cases**. Candidate likelihood and free generation measure different behaviors.
- In one historical run, roughly **74%** of the combined cross-entropy improvement came from terminal EOS prediction. See the [research guide](docs/research.md) and [saved loss audit](research/data/S15_historical_training_loss_audit.json).

LifeLM can produce fluent-looking errors and incoherent continuations. When enabled, the calculator is a deterministic tool. The paper is an independent report with a Zenodo DOI.

## Repository guide

| Path | Contents |
| --- | --- |
| [legacy/education](legacy/education/) | Educational models, labs, and retrospective Week 3 recovery |
| [lifelm_v02_week_3](lifelm_v02_week_3/) | Repaired Transformer and native inference |
| [playground](playground/) | Browser worker, Playground, Compare, Research, and local service infrastructure |
| [research](research/) | Published aggregates, scientific figures and validation utilities |
| [tools](tools/) | Model loading, export, artifact staging and verification |

See the [development history](docs/development-history.md), [contribution guide](CONTRIBUTING.md), and [citation](CITATION.cff). Source code uses [Apache 2.0](LICENSE). Published manuscript, research figures and aggregates use [CC BY 4.0](research/LICENSE.md).
