from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
from dataclasses import dataclass

import torch
from safetensors.torch import load_file
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from tokenizers import Tokenizer

from lifelm_v02_week_3.transformer import LifeLMGPT

from .artifacts import ArtifactStore, ArtifactInfo
from .registry import Registry, RegistryModel, RegistryTokenizer
from .protocol import RuntimeError_


class LoaderError(RuntimeError_):
    code = "model_load_failed"


@dataclass(frozen=True)
class LoadedAssets:
    model: LifeLMGPT
    tokenizer: Tokenizer
    model_config: dict[str, Any]
    eos_token_id: int
    metadata: dict[str, Any]


def _tensor_identity_hash(state_dict: dict[str, torch.Tensor]) -> str:
    """Compute a hash over sorted (name, dtype, shape, sha256(bytes)) to detect duplicate tensors."""
    hasher = hashlib.sha256()
    for name in sorted(state_dict.keys()):
        tensor = state_dict[name]
        hasher.update(name.encode())
        hasher.update(str(tensor.dtype).encode())
        hasher.update(str(tuple(tensor.shape)).encode())
        hasher.update(hashlib.sha256(tensor.cpu().numpy().tobytes()).digest())
    return hasher.hexdigest()


def _verify_arch_config(arch_config: dict[str, Any], state_dict: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Validate that the arch_config matches the state_dict tensor shapes."""
    expected_keys = {
        "token_embedding.weight": (arch_config["vocab_size"], arch_config["d_model"]),
        "final_norm.weight": (arch_config["d_model"],),
        "lm_head.weight": (arch_config["vocab_size"], arch_config["d_model"]),
        "lm_head.bias": (arch_config["vocab_size"],),
    }
    for i in range(arch_config["n_layer"]):
        expected_keys.update({
            f"blocks.{i}.norm1.weight": (arch_config["d_model"],),
            f"blocks.{i}.attention.q_proj.weight": (arch_config["d_model"], arch_config["d_model"]),
            f"blocks.{i}.attention.k_proj.weight": (arch_config["d_model"], arch_config["d_model"]),
            f"blocks.{i}.attention.v_proj.weight": (arch_config["d_model"], arch_config["d_model"]),
            f"blocks.{i}.attention.out_proj.weight": (arch_config["d_model"], arch_config["d_model"]),
            f"blocks.{i}.norm2.weight": (arch_config["d_model"],),
            f"blocks.{i}.ffn.gate_proj.weight": ((8 * arch_config["d_model"]) // 3, arch_config["d_model"]),
            f"blocks.{i}.ffn.up_proj.weight": ((8 * arch_config["d_model"]) // 3, arch_config["d_model"]),
            f"blocks.{i}.ffn.down_proj.weight": (arch_config["d_model"], (8 * arch_config["d_model"]) // 3),
        })

    for key, expected_shape in expected_keys.items():
        if key not in state_dict:
            raise LoaderError(f"Missing tensor in checkpoint: {key}")
        if state_dict[key].dtype != torch.float32:
            raise LoaderError(f"Unexpected dtype for {key}")
        actual_shape = tuple(state_dict[key].shape)
        if actual_shape != expected_shape:
            raise LoaderError(f"Shape mismatch for {key}: expected {expected_shape}, got {actual_shape}")

    # Check for unexpected keys
    unexpected = set(state_dict.keys()) - set(expected_keys.keys())
    if unexpected:
        raise LoaderError(f"Unexpected tensors in checkpoint: {sorted(unexpected)}")

    return arch_config


def load_model_from_safetensors(
    artifact_info: ArtifactInfo,
    tokenizer_info: ArtifactInfo,
    registry_model: RegistryModel,
    registry_tokenizer: RegistryTokenizer,
    device: str = "cpu",
) -> LoadedAssets:
    """Load model and tokenizer from verified safetensors files."""
    from tokenizers import Tokenizer
    if _file_sha256(artifact_info.path) != artifact_info.sha256 or _file_sha256(tokenizer_info.path) != registry_tokenizer.sha256:
        raise LoaderError("Artifact identity changed before loading")
    # Load state dict
    state_dict = load_file(str(artifact_info.path), device=device)

    # Validate architecture config matches state dict
    arch_config = registry_model.arch_config
    _verify_arch_config(arch_config, state_dict)

    # Build model config for LifeLMGPT
    model_config = {
        "vocab_size": arch_config["vocab_size"],
        "d_model": arch_config["d_model"],
        "num_heads": arch_config["n_head"],
        "transformer_blocks": arch_config["n_layer"],
        "context_length": arch_config["context"],
    }

    model = LifeLMGPT(model_config)
    if sum(p.numel() for p in model.parameters()) != registry_model.parameter_count:
        raise LoaderError("Parameter count mismatch")
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    # Load tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_info.path))
    if tokenizer.get_vocab_size() != registry_tokenizer.vocab_size:
        raise LoaderError(
            f"Tokenizer vocab size mismatch: expected {registry_tokenizer.vocab_size}, got {tokenizer.get_vocab_size()}"
        )

    eos_token_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_token_id != registry_tokenizer.eos_id:
        raise LoaderError(f"EOS token ID mismatch: expected {registry_tokenizer.eos_id}, got {eos_token_id}")

    # Verify tokenizer hash
    actual_tokenizer_hash = _file_sha256(tokenizer_info.path)
    if actual_tokenizer_hash != registry_tokenizer.sha256:
        raise LoaderError(
            f"Tokenizer SHA-256 mismatch: expected {registry_tokenizer.sha256}, got {actual_tokenizer_hash}"
        )

    metadata = {
        "model_id": registry_model.model_id,
        "name": registry_model.display_name,
        "checkpoint_sha256": registry_model.artifact.get("source_sha256"),
        "weights_sha256": artifact_info.sha256,
        "tokenizer_sha256": registry_tokenizer.sha256,
        "parameter_count": registry_model.parameter_count,
        "tensor_identity_hash": _tensor_identity_hash(state_dict),
    }

    return LoadedAssets(
        model=model,
        tokenizer=tokenizer,
        model_config=model_config,
        eos_token_id=eos_token_id,
        metadata=metadata,
    )


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()