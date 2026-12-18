# Playground limitations

LifeLM is a 99.6M-parameter experimental model. Fluency, exact answers and task performance vary by checkpoint and prompt. The [technical report](https://doi.org/10.5281/zenodo.25364437) is the reference for the scope of the training and evaluation evidence.

## Context and generation

The architecture supports a 2,048-token native window. Capacity to accept a prefix and ability to use its information are separate measurements. In the published context experiment, clean prompts raised the teacher-forced gold-over-foil margin. The 864 recorded free decodes yielded zero strict-exact and zero answer-line-exact matches under that protocol.

The locked confirmation did not establish an improvement from a candidate decoding preset. The default is a reproducibility reference. The calculator is deterministic application logic, and lookup or retrieval assistance is evaluated separately from native model generation. Benchmark contamination remains unknown.

## Browser execution

The [public Playground](https://lifelm.vercel.app/playground) uses WebAssembly in a worker and reads hash-verified artifacts from Hugging Face. FP16, INT8 and INT4 store eligible weights more compactly and reconstruct them for FP32 execution. Availability, peak memory, download time and throughput vary across devices. The app requires module workers, WebAssembly and a secure context. Each Compare pane runs sequentially so the browser can release the previous model session before loading another.

See [engineering verification](../../README.md#engineering-verification) and the [browser guide](../../docs/inference.md#browser) for the exercised runtime paths and build requirements.
