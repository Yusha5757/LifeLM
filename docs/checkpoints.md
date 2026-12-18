# Historical checkpoints

FCL03 Final is the default checkpoint. All entries share the same architecture and tokenizer.

| Model ID | Stage | Registry description |
| --- | --- | --- |
| `final` | post_training | Selected default checkpoint. |
| `s075` | post_training | Historical fallback checkpoint with unresolved training step and lineage. |
| `base` | pretraining | Selected pretrained Base checkpoint. |
| `early_pretrain` | pretraining | Earlier standalone pretrained best. |
| `colab_pretrain` | pretraining | Earlier Colab pretrained best. |
| `pretrain_last` | pretraining | Last main Kaggle pretraining checkpoint. |
| `s512_first` | sft | Early SFT512 attempt 8. |
| `s512_late` | sft | SFT512 attempt 32. |
| `foundation_lora` | foundation | Foundation native merged export. |
| `signed_quantity` | foundation | Signed quantity native export. |
| `fcl01_arm_a` | fcl01 | FCL-01 Arm A. |
| `fcl01_arm_b_cpt` | fcl01 | FCL-01 Arm B continued pretraining. |
| `fcl01_arm_b_final` | fcl01 | FCL-01 Arm B final. |
| `fcl02_sft64` | fcl02 | FCL-02 SFT64. |
| `fcl03_rolling_7750` | fcl03 | Recovered rolling checkpoint. |
| `fcl04_a240` | fcl04 | FCL-04 A240 selected export. |
| `fcl04_a400` | fcl04 | FCL-04 A400 boundary. |

Download a single model via the [native inference CLI](inference.md) or choose a variant on [Hugging Face](https://huggingface.co/Yusha7878/LifeLM).

Native file names use `checkpoints/{model_id}.safetensors`. ONNX variants use `onnx/{model_id}/{precision}/model.onnx` and `model.onnx.data`. The [artifact manifest](../release/artifact-hashes.json) records SHA-256 and bytes. The pinned browser catalog references the immutable revision verified across 154 files.
