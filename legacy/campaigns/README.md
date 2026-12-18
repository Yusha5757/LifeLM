# Historical post-training and evaluation code

These source modules preserve successive post-training and evaluation designs, including the project’s synthetic fixtures, checkpoint objectives, confirmation passes, data controls, causal evaluation, and generation experiments. They are retained for inspection and adaptation. Historical execution depended on campaign-specific local artifacts and manifests. Start with [training](../../docs/training.md) for supported public experiments and [evaluation](../../docs/evaluation.md) for validation over the published aggregates.

## Recovered training and research snapshots

| Source on main | Development purpose |
| --- | --- |
| [Pretraining resume](pretraining_resume/) | Resumption, optimizer state and recovery checks in the earlier training workflow |
| [Early SFT trainer](sft_phase95/) | Token-aligned supervised training, resumption and retention checks |
| [FCL-01](fcl01/) | Training arms, learning-rate probes and evaluation |
| [FCL-02](fcl02/) | SFT and retention tests, with [serialization and loss diagnostics](fcl02/diagnostics/) |
| [FCL-03](fcl03/) | Training controller, checkpointing, supervised objectives, causal visibility and tests |
| [Initial FCL-04](fcl04_initial/) | Original dense packing and retention gate before R5 |
| [FCL-04 R5](fcl04_r5/) | R5 resume, gating and CUDA parity changes plus changed FCL-03 modules |
| [Generation phase A](generation_phase_a/) and [Session 3](session_3/) | Earlier probe design, benchmark scoring and generation diagnostics |
| [Query follow-up](session_3_query/) | Historical query transfer and bridge evaluation |
| [Checkpoint evaluation](checkpoint_evaluation/) and [native verification](native_verification/) | Historical checkpoint provenance, evaluation and engineering probes |
| [Supplementary evaluation](supplementary/) | Saved evaluation design, intervention runners, worker scheduling and aggregation |

Snapshots share some modules. FCL-04 R5 stores its distinct code here and uses [the FCL-03 package](fcl03/src/fcl03/) as the reference for shared modules. The supplementary runner imports the [historical campaign package](campaign/). Campaign configs, data mounts, checkpoint assets and raw experimental records were environment specific. See the [paper](https://doi.org/10.5281/zenodo.25364437) for experiment scope and [evaluation](../../docs/evaluation.md) for a runnable public check.
