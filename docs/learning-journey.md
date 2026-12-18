# The LifeLM learning journey

The v0.1 plans introduce conditional probability, vector operations, classification, softmax, cross-entropy and gradient-based optimization. The v0.2 plans used small experiments to separate tensor shape, data alignment and gradient behavior from the scale of a full training run. The code and commits below establish the implementation milestones.

## Week 1 of v0.1 · From counts to samples

The [character tokenizer](../legacy/education/src/tokenizer.py) maps symbols to integer IDs and builds the reverse mapping. The [statistical implementation](../legacy/education/src/ngram.py) uses unigram and conditional bigram probabilities. For example, the synthetic sequence `banana` has two occurrences of `a` followed by `n` and one terminal `a`. Among its two observed outgoing transitions from `a`, both lead to `n`, so the unsmoothed estimate is 2/2. A unigram ignores the current character. A bigram conditions on it, samples a successor, and repeats. The historical loss and sample outputs came from a private corpus.

## Week 2 of v0.1 · Classification with a context window

[Supervised examples](../legacy/education/src/supervised_data.py) pair a window of characters with the next character. The [logistic classifier](../legacy/education/src/sklearn_lm.py) uses sparse categorical encodings and fits weights for next-character prediction. It can use more than one preceding character and repeatedly sample from predicted probabilities. A position-specific sparse input and a fixed context constrain what patterns its linear coefficients can combine.

## Week 3 of v0.1 · Attention in NumPy

The [NumPy lab](../legacy/education/src/attention.py) turns token vectors into query, key and value matrices. It computes scaled dot products and normalizes visible positions with softmax. Multiplying by values produces contextualized output vectors. The causal mask removes later positions from a query's normalization. This exercise demonstrates the forward computation with educational projections. An end-to-end next-token training objective arrives in v0.2.

## Week 1 of v0.2 · Trainable neural language modeling

The [character MLP](../legacy/education/lifelm_v02/model.py) embeds input IDs, transforms a fixed context and emits logits. [The training loop](../legacy/education/lifelm_v02/train_char.py) pairs sliding windows and next-character targets. PyTorch autograd differentiates cross-entropy through the output and embedding layers so optimizer steps update both. The [autograd lab](../legacy/education/docs_v02/autograd_scalar_lab.py) and [tiny overfit lab](../legacy/education/docs_v02/tiny_overfit_lab.py) show how the project checked that learning actually occurred.

## Week 2 of v0.2 · BPE and trainable causal attention

[Byte-pair encoding](../legacy/education/lifelm_v02_week_2/bpe_data_lab.py) lets frequently recurring byte sequences form subword tokens. The [single-head model](../legacy/education/lifelm_v02/single_head_lm.py) learns Q/K/V projections jointly with its embeddings and prediction head. In a batch, cross-entropy gradients flow from the output through the weighted V values, through softmax into the Q–K scores, and into the projection weights. Causal visibility keeps the next-token target outside the attended prefix. The [generation script](../legacy/education/lifelm_v02_week_2/generate_single_head.py) feeds predictions back into the growing context.

## Week 3 of v0.2 · The decoder and the scale-up

The [recovered index snapshot](https://github.com/Yusha5757/LifeLM/tree/archive/v0.2-staged-week3/legacy/education/lifelm_v02_week_3) includes multi-head attention labs, Transformer blocks, batching, data-preparation utilities and GPU training. The later working Transformer already has substantial changes, which are preserved independently in the retrospective history. The [repaired current model](../lifelm_v02_week_3/transformer.py) is the configuration tied to the released 99.6M checkpoint artifacts. Its 16 residual blocks use causal attention and SwiGLU, with rotary positions and RMSNorm, over a 2,048-token native window.

```mermaid
flowchart TB
  C["Character counts → categorical draws"] --> L["One-hot context → classifier logits"]
  L --> M["Learned character embeddings → MLP"]
  M --> S["BPE tokens → one causal attention head"]
  S --> T["Multi-head attention + residual decoder blocks"]
  T --> F["16 × LifeLM blocks · 640 width · 10 heads each"]
```

## Pretraining, revision and evaluation

The scaled model began from random initialization. Its next-token objective and gradient accumulation are visible in the recovered GPU trainer. It was later used as the starting point for continued pretraining and supervised fine-tuning. The collection includes a merged Foundation LoRA export and FCL branches. Checkpoint labels describe historical experiments, and the report presents matched endpoint comparisons because later branches performed differently across benchmarks.

The [loss-accounting investigation](../research/data/S15_historical_training_loss_audit.json) preserves the part of development where training metrics improved without equally reliable answers. Prompt serialization, label shifting, first-answer-token alignment, answer masks, token weighting and terminal EOS were all relevant. Approximate attribution of 74% of one early combined-loss improvement to EOS was a scoped observation. It showed why answer-token likelihood, direct answers and EOS loss deserved separate reporting. The historical aggregate contains the exact counts and notes on evidence boundaries.

Training-era debugging led into causal interventions, matched checkpoint evaluations and model behavior under controlled changes in context. The [published report](https://doi.org/10.5281/zenodo.25364437) and its supplement preserve that evidence. Likelihood tests, task-constrained interventions and assisted inference are documented with their own denominators and interpretation.

## From checkpoints to a usable system

Native inference made loading, cache-aware decoding and sampling inspectable. Browser deployment then needed a different artifact format and runtime. ONNX graphs and external tensor data let a worker execute the network, while hash-checked catalogs bind the tokenizer, graph and weight identities. The final engineering work added separate Playground and Compare settings, browser generation, precision selection and a research view. All 17 checkpoint identities are represented across four storage formats. See [checkpoint details](checkpoints.md), [inference](inference.md) and [historical recovery](development-history.md).

The exact [staged Transformer file](../legacy/education/snapshots/week3-staged-transformer.py) is also available directly in the main checkout. The educational [attention mathematics notes](../legacy/education/src/attention-math.md) and the later [historical loss diagnostics](../legacy/campaigns/fcl02/diagnostics/) preserve the progression from matrix operations to debugging a supervised objective.
