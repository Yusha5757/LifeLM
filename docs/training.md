# Training

The original [GPU trainer](../legacy/education/lifelm_v02_week_3/train_gpu.py) constructs the decoder from random initialization. It uses next-token labels, AdamW, AMP and gradient accumulation. `batches.py` reads the encoded split files, and the historical corpus utilities are retained beside it. The [staged Week 3 branch](https://github.com/Yusha5757/LifeLM/tree/archive/v0.2-staged-week3) provides the internally contemporaneous snapshot.

The public release reproduces the architecture, implementations and checkpoint inference. Recreating the historical training runs requires the original rights-restricted data, evaluation setup, hardware and run state. For independent experiments, use your own licensed text, split before tokenization, train the tokenizer on the training split, and use valid `uint16` IDs for the historical batcher. A small controlled run can check the learning path before use of a GPU:

```bash
python -m tools.train_synthetic
```

Continue pretraining to adapt next-token likelihood on additional text. For supervised fine-tuning, define the response boundary and assign shifted labels before applying the answer mask. Log answer-content and EOS loss separately. Keep held-out cases fixed across arms and evaluate both strict generation and candidate likelihood. The [historical loss audit](../research/data/S15_historical_training_loss_audit.json) describes what was observed in LifeLM's own experiments.

The archives also expose the [early supervised training loop](../legacy/education/lifelm_v02_week_3/train_sft.py), [pretraining resumption](../legacy/campaigns/pretraining_resume/), [FCL-02 loss diagnostics](../legacy/campaigns/fcl02/diagnostics/) and [FCL-03 training core](../legacy/campaigns/fcl03/). See the [campaign inventory](../legacy/campaigns/) for the relationship between recovered snapshots and their historical inputs.
