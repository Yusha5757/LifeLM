# LifeLM

**From character frequencies to a 99.6-million-parameter language model and a study of how it uses context.**

**Yusha Ali** built LifeLM at age 17 as his first independent machine learning and research project. It started with conditional probability and a simple question about which character comes next. It grew into a language model trained from scratch, a collection of historical checkpoints, an independent report on causal interventions, and a Playground that runs the model in a browser.

[![Source release](https://img.shields.io/badge/release-v0.2.0-28784f)](https://github.com/Yusha5757/LifeLM/releases/tag/v0.2.0)
[![LifeLM checks](https://github.com/Yusha5757/LifeLM/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Yusha5757/LifeLM/actions/workflows/ci.yml)
[![Source license Apache 2.0](https://img.shields.io/badge/source-Apache%202.0-44536a)](LICENSE)
[![Research on Zenodo](https://img.shields.io/badge/research-Zenodo-2563a6)](https://doi.org/10.5281/zenodo.25364437)
[![Model artifacts on Hugging Face](https://img.shields.io/badge/models-Hugging%20Face-e7ae35)](https://huggingface.co/Yusha7878/LifeLM)

| Model and artifacts | Research record |
| --- | --- |
| **99,631,744 parameters**, 16 Transformer blocks, 160 attention heads | **31,446 completed experimental jobs** across two campaigns |
| **17 historical checkpoints** and **68 ONNX browser variants** | **578,759 experimental records** reconciled from saved metadata, including pilots |

A job can produce multiple records. Prompt variants, seeds, checkpoints and repeated interventions can share inputs, so multiple records can depend on the same underlying case.

**Start here** · [Open the Playground](https://lifelm.vercel.app/playground) · [Run a checkpoint](#run-one-checkpoint) · [Read the paper](https://doi.org/10.5281/zenodo.25364437) · [Browse the complete commit history](https://github.com/Yusha5757/LifeLM/commits/main/)

## Contents

- [The learning journey](#the-learning-journey)
- [Architecture and training](#architecture-and-training)
- [Research](#research)
- [Checkpoints and Playground](#checkpoints-and-playground)
- [Development history](#development-history)
- [Engineering verification](#engineering-verification)
- [Run one checkpoint](#run-one-checkpoint)
- [Limitations, citation and license](#limitations-citation-and-license)

<a id="from-first-principles-to-lifelm"></a>

## The learning journey

![Eight stages of LifeLM development from probability to browser inference and publication](docs/assets/development.svg)

### LifeLM v0.1, Week 1 · Count the next character

The first stage involved preparing a corpus, building a character vocabulary and writing mappings between symbols and integer IDs. The unigram model counted characters over the whole corpus. The bigram model counted outgoing transitions for each character and normalized them to estimate the probability of the next character given the current one. Sampling a character and using it as the next input made the predictor autoregressive. A bigram could learn that some transitions were common, but its one-character memory discarded the rest of the prefix. [Tokenizer](legacy/education/src/tokenizer.py) · [Statistical model](legacy/education/src/ngram.py) · [Week 1 commit](https://github.com/Yusha5757/LifeLM/commit/f83dd73)

### LifeLM v0.1, Week 2 · Learn a classifier

Each sliding character window was converted into a supervised example whose target was the character immediately after it. A sparse, position-specific one-hot representation fed a scikit-learn logistic regression classifier. Its fitted coefficients let several positions influence the predicted distribution, and sampling from that distribution produced continuations. The classifier was more expressive than a table of bigram counts. Its features still expected a fixed window and its weights acted on hand-defined inputs. That made learned vector representations worth exploring. [Example construction](legacy/education/src/supervised_data.py) · [Scikit-learn implementation](legacy/education/src/sklearn_lm.py) · [Week 2 commit](https://github.com/Yusha5757/LifeLM/commit/c52b7ed)

### LifeLM v0.1, Week 3 · Compute attention in NumPy

The NumPy lab made attention explicit. It projects token vectors into queries, keys and values, scales the query–key dot products, masks future positions, and uses row-wise softmax to form weights over the visible prefix. Multiplying those weights by values produces a contextual vector. The small matrices made it possible to inspect every operation. The embeddings and projection matrices were randomly initialized, so the resulting attention patterns demonstrated the computation. An end-to-end prediction loss and trained attention weights came later. [NumPy lab](legacy/education/src/attention.py) · [Original mathematical notes](legacy/education/src/attention-math.md) · [Attention commit](https://github.com/Yusha5757/LifeLM/commit/787b3ff)

### LifeLM v0.2, Week 1 · Train a neural language model

Moving to PyTorch meant learning what happens between a tensor and a parameter update. The character MLP turns IDs into trainable embeddings, combines a fixed window in hidden layers and emits logits. Cross-entropy provides the objective. Backpropagation and autograd send gradients through the output layers into the embeddings, and the optimizer changes the parameters. The labs check individual gradients, overfit a tiny batch, inspect validation loss and reload a checkpoint. Those checks helped distinguish a learning model from a forward pass that merely returned plausible tensor shapes. The character vocabulary and fixed-window design still limited the model. [Character MLP](legacy/education/lifelm_v02/model.py) · [Training loop](legacy/education/lifelm_v02/train_char.py) · [PyTorch milestone](https://github.com/Yusha5757/LifeLM/commit/b2c3da6)

### LifeLM v0.2, Week 2 · Train causal attention

With byte-level BPE, common sequences could be represented as subword tokens while uncommon text remained representable in bytes. The next model learns Q, K and V projections jointly with embeddings and its vocabulary head. Prediction loss flows through the weighted values and the attention scores into the projection weights. The causal mask restricts what each token can see during training, so the same model can generate a continuation one subword at a time. This stage made attention part of the trainable next-token path using a single head. [BPE preparation](legacy/education/lifelm_v02_week_2/bpe_data_lab.py) · [Single-head model](legacy/education/lifelm_v02/single_head_lm.py) · [Week 2 commit](https://github.com/Yusha5757/LifeLM/commit/a23aca0)

### LifeLM v0.2, Week 3 · Build a decoder

The multi-head lab moved from one attention stream to parallel heads. The decoder added stacked blocks, residual connections, normalization and feed-forward transformations, along with corpus preparation, encoded batches and GPU training. The Week 3 records preserve both educational exercises and a staged Transformer configured for the eventual model width. The later working version carries more substantial implementation changes. The repaired release adds the inference and cache behavior used with the published model files. [Multi-head lab](legacy/education/lifelm_v02_week_3/multihead_lab.py) · [Exact staged Transformer](legacy/education/snapshots/week3-staged-transformer.py) · [Later working Transformer](legacy/education/lifelm_v02_week_3/transformer.py)

<a id="architecture-and-checkpoints"></a>

## Architecture and training

![LifeLM decoding path from byte-level tokenization to repeating token selection](docs/assets/decoder.svg)

The [LifeLMGPT implementation](lifelm_v02_week_3/transformer.py) uses two residual updates per block. The attention update mixes information from the causal prefix using queries and keys rotated by position. The feed-forward update uses SwiGLU to transform each token’s representation. Final RMSNorm feeds an untied vocabulary projection. The new token joins the prefix for the next step. Native and browser inference can reuse prior keys and values.

| Component | Verified configuration |
| --- | --- |
| Parameters | 99,631,744 |
| Decoder and attention | 16 residual blocks, 10 causal self-attention heads per block |
| Dimensions | 640 model width, 64 per head, 1,706 SwiGLU intermediate width |
| Tokenizer and context | 16,384 byte-level BPE tokens, 2,048-token native context, EOS ID 0 |
| Position, normalization and output | RoPE, RMSNorm, untied vocabulary matrix with output bias |

### Scaling and the evidence left by training

The scaled model began from random initialization and learned next-token prediction during pretraining. Post-training branched into continued pretraining, supervised fine-tuning, a merged Foundation LoRA checkpoint and the FCL experimental campaigns. Their surviving source shows work on resumption, validation, retention, prompt construction and model selection. The runs had different goals and recoverable evidence. A later run can improve a target benchmark while losing ground elsewhere. [Historical training source](legacy/campaigns/) · [Training guide](docs/training.md)

Prompt format was a practical problem. `Question:` and `Answer:` create a different token prefix from `User:` and `Assistant:`. If a training mask omits the first answer target or scores earlier prompt positions, the loss can measure a different behavior from the intended one. The surviving code illustrates joint tokenization, checking that the prompt IDs remain a prefix, masking prompt targets and padding, and aligning the first answer target to the final prompt position. It also shows why averaging differently sized microbatch losses can change the effective weighting.

The clearest warning came from an early SFT comparison on 48 held-out examples. Overall cross-entropy fell from 4.2474 to 3.4030 nats per target, but roughly **74% of the reduction came from improved terminal EOS prediction**. In a separate 64-prompt behavior panel, the model stopped at EOS on 61 prompts after training, up from five. Usable responses rose from one to five. Prompt-format and loss-accounting work motivated better checks, but the matched traces needed to attribute a capability gain to the recalled FCL repair were unavailable. [Historical loss audit](research/data/S15_historical_training_loss_audit.json) · [Recovered diagnostics](legacy/campaigns/fcl02/diagnostics/)

Checkpoint identity later became its own engineering problem. Four converted files failed the original tensor-identity comparison, and three additional checkpoint exports were missing. The intended source checkpoints were recovered and re-verified before publication. Native and browser inference were then checked against typed artifact identities, tokenizer behavior, cached decoding and selected generation settings. [Artifact record](release/artifact-hashes.json) · [Architecture details](docs/architecture.md)

## Research

In **_Causal Interventions and Behavior in LifeLM, a 99.6 Million Parameter Language Model_**, the study examines how a model can show measurable internal predictive structure and favor a correct continuation when scored directly, yet fail to produce that answer when decoding freely. This is an independent technical report. [Paper PDF](https://zenodo.org/records/25364437/files/LifeLM_Yusha_Ali_Paper.pdf?download=1) · [Supplement PDF](https://zenodo.org/records/25364437/files/LifeLM_Yusha_Ali_Supplement.pdf?download=1) · [Published aggregates](research/data/) · [Figure and validation scripts](research/scripts/)

The program compares matched checkpoint outputs and public benchmarks, then intervenes on a selected model. Zero and mean head ablations, component removals and head-pair interventions ask how changing a computation affects target loss. Residual-stream and head patching restore clean activations in corrupted runs to test what information can rescue a prediction. Context and induction-like experiments put these tests on controlled prompts. The supplementary attention sweep contains 61,440 head–prompt–mode cases within this wider research program.

Gold-versus-foil scoring measures preference between specified continuations, and free generation tests whether decoding reaches the desired answer. Calculator and retrieval assistance probe whether supplying information changes the generated result. A separate locked decoding comparison tests whether alternative settings merit replacing the application preset. Parameter drift, centered kernel alignment (CKA), spectral summaries and numerical inference parity examine changes to representations, weights and execution. [Research guide](docs/research.md) · [Supplementary campaign source](legacy/campaigns/supplementary/)

### Scientific findings

| Comparison | What the study recorded |
| --- | --- |
| Checkpoint benchmarks | SciQ moved from **64.70% Base** to **70.20% Final** over 1,000 items. BoolQ moved from **62.33% Base** to **56.25% Final** over 1,152. |
| Head ablation | Zeroing L13H9 raised target NLL by **1.15 nats per target token**, a weighted mean across 192 prompts. |
| Activation patching | L14H0 restored **1.94 nats** of target sequence NLL on repeated-pattern prompts. Final-block last-position residual patching rescued **1.315 nats** of sequence NLL across 32 aligned pairs. |
| Context | Clean-condition mean gold-minus-foil margins were **+1.32** and **+1.59 nats per token** in the main and extension cohorts. All **72 clean cells** had positive means. The **864 free decodes** had zero strict-exact and zero answer-line-exact successes. |
| Assistance | Combined calculator and retrieval assistance yielded **2/144** strict matches on supported prompts. The separate deterministic calculator-or-abstain rule scored **240/240** across supported, conflicting and missing synthetic trials. |
| Training drift | Final-to-Base mean linear CKA was **0.997** across blocks and eight prompt panels. The output projection’s relative parameter-norm change was **13.63%**. |
| Locked decoding confirmation | No candidate met the promotion rule on the locked confirmation set. |

[![Context margins by fixture and matched cell contrasts](research/figures/fig2_context.png)](research/figures/fig2_context.png)

*Context likelihood.* Clean evidence raised the relative preference for a specified correct continuation. Pooling clean, near-miss, missing and conflicting fixtures hides the differences between conditions. This figure uses saved likelihood aggregates. The zero-success decoding result is a separate measurement.

[![Head ablations and component interventions across Transformer blocks](research/figures/fig3_heads.png)](research/figures/fig3_heads.png)

*Prediction dependence.* A small number of heads produced large loss increases when zeroed, while effects elsewhere could be small or negative. Components and heads are evaluated under different interventions. The values here are changes in nats per target token.

[![Residual patching by layer and selected-head patching on copy and repeated-pattern tasks](research/figures/fig4_patching.png)](research/figures/fig4_patching.png)

*Activation patching.* The late residual patch has a short path to the output projection. Large rescue establishes that useful information is present at the patched site. The selected-head comparison shows stronger effects on repeated patterns than on the copy task.

[![Linear CKA against Base and relative parameter change by parameter group](research/figures/fig5_representations.png)](research/figures/fig5_representations.png)

*Representations and weights.* A high mean CKA for Final can coexist with larger changes in its output projection and different observed behavior. The plots use different measures of similarity. See the [checkpoint benchmark matrix](research/figures/fig1_checkpoints.png) for the full set of matched comparisons.

## Checkpoints and Playground

The 17 checkpoints span early pretraining, Base and the last main pretraining checkpoint, initial SFT attempts, the Foundation exports, and FCL training branches. Keeping them permits matched comparisons across training decisions and exposes trade-offs that a single final checkpoint would hide. FCL03 Final is the default for inference. The artifacts authenticate `s075` as a historical checkpoint, and its exact training step and lineage remain unresolved. [Full checkpoint catalog](docs/checkpoints.md) · [Verified model files](https://huggingface.co/Yusha7878/LifeLM)

Each checkpoint has four ONNX weight-storage formats, for **17 × 4 = 68** browser variants. FP32 uses full-width weights. FP16 casts eligible matrices to half precision. INT8 and packed INT4 use symmetric block quantization. Reduced formats reconstruct eligible weights for FP32 computation. Generation and benchmark scores can vary by format. Peak RAM and decoding speed also depend on the device and runtime.

The Playground loads the selected checkpoint and precision from Hugging Face into an ONNX Runtime Web worker. It includes chat and completion modes, sampling and context controls, token inspection, independent model and settings selection in Compare, and a Research dashboard and architecture view. Browser performance and memory use depend on the device. The screenshot shows the public Playground after a real Final INT4 generation. [Open the Playground](https://lifelm.vercel.app/playground). [Browser guide](docs/inference.md#browser) · [Local mobile settings screenshot](docs/assets/playground-mobile-local.png)

[![LifeLM Playground showing a completed hosted Final INT4 generation](docs/assets/playground-hosted.png)](docs/assets/playground-hosted.png)

## Development history

[Browse all commits on main](https://github.com/Yusha5757/LifeLM/commits/main/) · [Historical recoveries](docs/development-history.md) · [Full learning notes](docs/learning-journey.md)

| Date (UTC) | Milestone |
| --- | --- |
| September 12, 2026 | [Corpus preparation and tokenizer foundation](https://github.com/Yusha5757/LifeLM/commit/d6886d1) |
| September 17–24, 2026 | [Statistical sampling](https://github.com/Yusha5757/LifeLM/commit/f83dd73), followed by the [fixed-window classifier](https://github.com/Yusha5757/LifeLM/commit/c52b7ed) |
| October 10, 2026 | [NumPy attention](https://github.com/Yusha5757/LifeLM/commit/787b3ff) and [v0.1 evaluation](https://github.com/Yusha5757/LifeLM/commit/aa36dca) |
| October 23 and 31, 2026 | [Trained character MLP](https://github.com/Yusha5757/LifeLM/commit/b2c3da6), then [single-head causal BPE model](https://github.com/Yusha5757/LifeLM/commit/a23aca0) |
| December 16, 2026 | [Initial Playground implementation](https://github.com/Yusha5757/LifeLM/commit/5c28a91) through the [verified ONNX milestone](https://github.com/Yusha5757/LifeLM/commit/38bbc51) |
| December 18, 2026 | Retrospective preservation of the [Week 3 Git index](https://github.com/Yusha5757/LifeLM/commit/65790c2), [later working model](https://github.com/Yusha5757/LifeLM/commit/d29ce60), and [campaign source](https://github.com/Yusha5757/LifeLM/commit/8082392), followed by the [source release](https://github.com/Yusha5757/LifeLM/releases/tag/v0.2.0) |

The v0.2 repository descended from v0.1. A separate Playground development line was later connected to the public history. All 21 replayed development commits are reachable from `main`. Their original authors, dates and commit messages were retained. Removing private files and replacing original contact metadata changed the commit IDs. Original objects are preserved privately. Recovered working-tree and index contributions are recorded as retrospective commits on the dates they were made.

Archival references · [v0.1](https://github.com/Yusha5757/LifeLM/tree/archive/v0.1) · [v0.2 development](https://github.com/Yusha5757/LifeLM/tree/archive/v0.2-development) · [staged Week 3](https://github.com/Yusha5757/LifeLM/tree/archive/v0.2-staged-week3) · [working Week 3](https://github.com/Yusha5757/LifeLM/tree/archive/v0.2-week3-working) · [Playground development](https://github.com/Yusha5757/LifeLM/tree/archive/playground-development)

### Repository guide

| Location | Contents |
| --- | --- |
| [legacy/education](legacy/education/) | Weekly statistical, neural and Transformer implementations |
| [legacy/campaigns](legacy/campaigns/) | Recovered training, post-training and evaluation source |
| [lifelm_v02_week_3](lifelm_v02_week_3/) | Verified decoder and native inference stack |
| [playground](playground/) | Browser generation, Compare and Research |
| [research](research/) | Published aggregates, plots and reproduction scripts |
| [docs](docs/) | Technical guides and historical provenance |

## Engineering verification

The verification record binds all **17 checkpoint identities** and **154 model and tokenizer files** to published artifacts. Saved browser evidence covers **68 variants and 1,768 parity cases**. Those runs compare FP32 browser outputs with PyTorch references and reduced-storage outputs with matching ONNX CPU references. The preserved case matrix covers selected workloads and settings.

The source release reran **194 Python engineering tests**, **139 historical inference tests** and **10,000 tokenizer parity cases**, along with JavaScript tests, TypeScript checking and the production build. It verified CPU generation using the published Final weights, real local browser generation, and a sequential Compare run with independent panes. Hosted smoke tests loaded Final INT4 and INT8 and ran Final and Base in Compare. [GitHub Actions](https://github.com/Yusha5757/LifeLM/actions/workflows/ci.yml) exercises the Python and browser build paths. [Reproducibility guide](docs/reproducibility.md) describes what each test establishes.

The [aggregate validator](research/scripts/check_aggregates.py) checks the published tables. The [figure script](research/scripts/make_figures.py) regenerates the published figures from those aggregates. Those workflows reproduce saved summaries and plots. Replicating the original training and raw experiments requires additional rights-restricted inputs and historical run state.

## Run one checkpoint

With Git and Python 3.12:

```bash
git clone https://github.com/Yusha5757/LifeLM.git
cd LifeLM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-inference.txt
python -m tools.public_inference --prompt "The next number after two is" --tokens 12
```

The script downloads the selected Safetensors file and the shared tokenizer from a pinned Hugging Face revision. It checks their byte counts and SHA-256 digests before running greedy CPU inference. Add `--model base` for Base or `--local /path/to/artifacts` to reuse downloaded files. See the [browser build](docs/inference.md#browser), [historical training and synthetic example](docs/training.md), and [aggregate evaluation commands](docs/evaluation.md).

## Limitations, citation and license

LifeLM generates inconsistent answers. The research tests narrow tasks and the benchmark contamination status is unknown. Some historical raw records and matched repair traces could not be recovered for the report. The exact ancestry of `s075` is unresolved, and independent replication of the original training runs remains open. Browser parity covers specific configurations and observed devices, so supported formats, memory use and speed can vary in practice. The report has not been peer reviewed.

**Cite** Yusha Ali (2026), _Causal Interventions and Behavior in LifeLM, a 99.6 Million Parameter Language Model_, independent technical report. [DOI 10.5281/zenodo.25364437](https://doi.org/10.5281/zenodo.25364437) · [CITATION.cff](CITATION.cff)

The [original source](LICENSE) and [published model artifacts](https://huggingface.co/Yusha7878/LifeLM) use Apache 2.0 to the extent of the author’s rights. The original published paper, aggregate data and figures use [CC BY 4.0](research/LICENSE.md). Third-party material retains its own terms. The private training corpus is outside the public release.

LifeLM was built to follow one idea from counting the next character to training a model, testing what changes its predictions and making it usable on someone else’s device. The aim was for the public record to include the early implementations and the failures, because both explain the questions that shaped the research.
