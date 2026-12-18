# Architecture

[`LifeLMGPT`](../lifelm_v02_week_3/transformer.py) maps token IDs into 640-dimensional embeddings. Sixteen pre-normalized residual blocks apply ten-head, 64-dimensional causal self-attention and a SwiGLU MLP. RoPE rotates query and key dimensions, with separate position offsets during cached inference. RMSNorm is used within blocks and before the untied biased vocabulary projection.

The SwiGLU intermediate dimension is 1,706. Embedding and output head widths correspond to the 16,384-entry byte-level BPE vocabulary. Context is 2,048 tokens and EOS is ID 0. The full model has 99,631,744 trainable parameters.

```mermaid
flowchart LR
  A["BPE IDs"] --> B["16,384 × 640 embedding"]
  B --> C["16 residual blocks"]
  C --> D["RMSNorm"]
  D --> E["Untied vocabulary projection"]
  C -. "Per block" .-> F["RMSNorm → causal RoPE attention → residual → RMSNorm → SwiGLU → residual"]
```

The native and browser runtimes reuse cached keys and values during decoding. Reduced-storage ONNX variants reconstruct eligible weights into FP32 for compute. Use the [model catalog](checkpoints.md) for checkpoint names and the [inference guide](inference.md) for execution paths.
