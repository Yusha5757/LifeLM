from pathlib import Path
import hashlib
import torch
from dataclasses import dataclass
from typing import Optional

from lifelm_v02_week_3.transformer import LifeLMGPT


FCL03_FINAL_CHECKPOINT_SHA256 = (
    "c098ffcc408ec9e200f608beae2ca3e0456431bbbd49f78b05a95ae01b0a068f"
)
FCL03_FINAL_WEIGHTS_SHA256 = (
    "ff70da84e4ef20b9e32e520cf3d0562a30a0a5bb062d174c6ea1941f2aa33290"
)

FCL03_S075_CHECKPOINT_SHA256 = (
    "b9318ed66a004dc8ee2829fb093bc73b29bcf5bcd8b3a728597f639327181a31"
)
FCL03_S075_WEIGHTS_SHA256 = (
    "995bdcbad67ebe9f05dc37a006b8615019db4645b221916c8aff247115ca49bf"
)

TOKENIZER_SHA256 = (
    "157139295bf7fc4c8e6251bc1517e1ca90"
    "ea1fe869956d67f3bf72bc429891ec"
)

DEFAULT_MODEL = "fcl03_final"

MODEL_REGISTRY = {
    "fcl03_final": {
        "name": "FCL-03 Final",
        "checkpoint_path": "FCL03_FINAL_RESULTS/fcl03_outputs/final_candidates/final.pt",
        "checkpoint_sha256": FCL03_FINAL_CHECKPOINT_SHA256,
        "weights_sha256": FCL03_FINAL_WEIGHTS_SHA256,
        "description": "Default LifeLM v0.2 model after FCL-03 post-training campaign",
    },
    "fcl03_s075": {
        "name": "s075",
        "checkpoint_path": "independent-research/FCL-04-GPU/attachments/FCL04_S075_NATIVE.pt",
        "checkpoint_sha256": FCL03_S075_CHECKPOINT_SHA256,
        "weights_sha256": FCL03_S075_WEIGHTS_SHA256,
        "description": "Historical fallback checkpoint with unresolved training step and lineage",
    },
}


@dataclass(frozen=True)
class ModelMetadata:
    model_id: str
    name: str
    checkpoint_path: str
    checkpoint_sha256: str
    weights_sha256: str
    description: str
    vocab_size: int = 16384
    d_model: int = 640
    num_heads: int = 10
    transformer_blocks: int = 16
    context_length: int = 2048
    eos_token_id: int = 0
    parameter_count: int = 99631744
    dtype: str = "float32"

    def to_dict(self):
        return {
            "model_id": self.model_id,
            "name": self.name,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "weights_sha256": self.weights_sha256,
            "description": self.description,
            "architecture": {
                "vocab_size": self.vocab_size,
                "d_model": self.d_model,
                "num_heads": self.num_heads,
                "transformer_blocks": self.transformer_blocks,
                "context_length": self.context_length,
                "eos_token_id": self.eos_token_id,
                "parameter_count": self.parameter_count,
                "dtype": self.dtype,
            },
        }


def get_model_metadata(model_id: str) -> ModelMetadata:
    if model_id not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model identifier: {model_id}. Available: {list(MODEL_REGISTRY.keys())}")
    info = MODEL_REGISTRY[model_id]
    return ModelMetadata(
        model_id=model_id,
        name=info["name"],
        checkpoint_path=info["checkpoint_path"],
        checkpoint_sha256=info["checkpoint_sha256"],
        weights_sha256=info["weights_sha256"],
        description=info["description"],
    )


def list_available_models() -> list[dict]:
    return [get_model_metadata(mid).to_dict() for mid in MODEL_REGISTRY.keys()]


def file_sha256(path):

    hasher = hashlib.sha256()

    with open(path, "rb") as file:

        while chunk := file.read(1024 * 1024):
            hasher.update(chunk)

    return hasher.hexdigest()


def verify_sha256(path, expected_hash):

    actual_hash = file_sha256(path)

    if actual_hash != expected_hash:
        raise ValueError(
            f"SHA-256 mismatch for {path}\n"
            f"Expected: {expected_hash}\n"
            f"Actual: {actual_hash}"
        )

    return actual_hash


def resolve_tokenizer_path(project_root: Optional[Path] = None) -> Path:
    """Resolve the canonical packaged tokenizer, or an original historical layout.

    All layouts must contain the identical authenticated tokenizer. A corrupt
    higher-priority file is an error, not a reason to silently use another file.
    """
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    paths = (
        root / "lifelm_v02_week_3/data/tokenizer.json",
        root / "FCL05_R5_FINAL_RESULTS/fcl04-production/context-fixed-data/tokenizer.json",
        root / "lifelm_v02_week_3/data/bpe_16k/tokenizer.json",
    )
    for path in paths:
        if path.exists() or path.is_symlink():
            verify_sha256(path, TOKENIZER_SHA256)
            return path
    raise FileNotFoundError("Authenticated LifeLM tokenizer not found; checked: " + ", ".join(map(str, paths)))


def load_assets(
    checkpoint_path,
    tokenizer_path,
    device="cpu",
    expected_checkpoint_hash=None,
    expected_tokenizer_hash=TOKENIZER_SHA256,
):

    if expected_checkpoint_hash is not None:
        verify_sha256(
            checkpoint_path,
            expected_checkpoint_hash
        )

    verify_sha256(
        tokenizer_path,
        expected_tokenizer_hash
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    config = checkpoint["model_config"]

    model = LifeLMGPT(config)

    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )

    model.to(device)
    model.eval()

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    if tokenizer.get_vocab_size() != config["vocab_size"]:
        raise ValueError("Tokenizer vocabulary size mismatch")

    eos_token_id = tokenizer.token_to_id("<|endoftext|>")

    if eos_token_id != 0:
        raise ValueError("Unexpected EOS token ID")

    return model, tokenizer, config, eos_token_id


def load_model(model_id: str = DEFAULT_MODEL, device: str = "cpu", project_root: Optional[Path] = None):
    if project_root is None:
        project_root = Path(__file__).resolve().parents[2]

    metadata = get_model_metadata(model_id)
    checkpoint_path = project_root / metadata.checkpoint_path
    tokenizer_path = resolve_tokenizer_path(project_root)

    model, tokenizer, config, eos_token_id = load_assets(
        checkpoint_path=checkpoint_path,
        tokenizer_path=tokenizer_path,
        device=device,
        expected_checkpoint_hash=metadata.checkpoint_sha256,
    )

    return model, tokenizer, config, eos_token_id, metadata


if __name__ == "__main__":
    import sys

    for model_id in ["fcl03_final", "fcl03_s075"]:
        print(f"\n=== Testing {model_id} ===")
        try:
            model, tokenizer, config, eos_token_id, metadata = load_model(model_id)
            print(f"Model: {metadata.name}")
            print(f"Description: {metadata.description}")
            print(f"Parameters: {sum(p.numel() for p in model.parameters())}")
            print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
            print(f"Context length: {config['context_length']}")
            print(f"EOS token ID: {eos_token_id}")
            print(f"Training mode: {model.training}")
            print("Checkpoint identity verified")
            print("Tokenizer identity verified")
        except Exception as e:
            print(f"Failed to load {model_id}: {e}")
            sys.exit(1)

    print("\n=== Testing hash verification ===")
    tokenizer_path = resolve_tokenizer_path()
    try:
        verify_sha256(tokenizer_path, "0" * 64)
    except ValueError as error:
        print("Expected hash mismatch detected")
    else:
        raise AssertionError("Incorrect hash was accepted")

    print("\n=== Testing unknown model ===")
    try:
        get_model_metadata("unknown_model")
    except ValueError as e:
        print(f"Expected error: {e}")

    print("\nAll artifact identity tests passed")
