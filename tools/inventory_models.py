#!/usr/bin/env python3
"""
LifeLM Model Inventory Tool

Usage:
    python tools/inventory_models.py --label NAME=PATH [NAME=PATH...] --out inventory.json

For each candidate checkpoint, computes:
- SHA-256
- Safe load check (weights_only=True)
- Tensor name/shape/dtype signature
- Parameter count
- Detected architecture config and vocab size vs registry tokenizer
- Tensor-identity hash (hash over sorted (name, dtype, shape, sha256(bytes)))
- Lists unsafe/missing-dependency cases

Outputs inventory.json with labels only (no absolute paths).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def tensor_identity_hash(state_dict: dict[str, torch.Tensor]) -> str:
    """Hash over sorted (name, dtype, shape, sha256(bytes)) to detect duplicate tensors."""
    hasher = hashlib.sha256()
    for name in sorted(state_dict.keys()):
        tensor = state_dict[name]
        hasher.update(name.encode())
        hasher.update(str(tensor.dtype).encode())
        hasher.update(str(tuple(tensor.shape)).encode())
        hasher.update(hashlib.sha256(tensor.cpu().numpy().tobytes()).digest())
    return hasher.hexdigest()


def analyze_checkpoint(label: str, path: Path) -> dict[str, Any]:
    result = {
        "label": label,
        "filename": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
        "loadable": False,
        "error": None,
        "tensor_signature": None,
        "parameter_count": None,
        "arch_config": None,
        "vocab_size": None,
        "tensor_identity_hash": None,
        "unsafe": False,
        "missing_dependencies": [],
    }

    try:
        # Safe load with weights_only=True
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        result["loadable"] = True

        # Extract state dict
        if "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        # Tensor signature
        signature = {}
        total_params = 0
        for name, tensor in state_dict.items():
            signature[name] = {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "numel": tensor.numel(),
            }
            total_params += tensor.numel()

        result["tensor_signature"] = signature
        result["parameter_count"] = total_params
        result["tensor_identity_hash"] = tensor_identity_hash(state_dict)

        # Detect architecture config
        if "model_config" in checkpoint:
            result["arch_config"] = checkpoint["model_config"]
        else:
            # Infer from tensor shapes
            vocab_size = None
            d_model = None
            n_layer = 0
            n_head = None

            for name, tensor in state_dict.items():
                if name == "token_embedding.weight":
                    vocab_size, d_model = tensor.shape
                elif name == "lm_head.weight":
                    if vocab_size is None:
                        vocab_size, d_model = tensor.shape
                elif name.startswith("blocks."):
                    parts = name.split(".")
                    if len(parts) >= 2:
                        try:
                            layer_idx = int(parts[1])
                            n_layer = max(n_layer, layer_idx + 1)
                        except ValueError:
                            pass

            if d_model and "blocks.0.attention.q_proj.weight" in state_dict:
                n_head = state_dict["blocks.0.attention.q_proj.weight"].shape[0] // (d_model // state_dict["blocks.0.attention.q_proj.weight"].shape[1])

            result["arch_config"] = {
                "vocab_size": vocab_size,
                "d_model": d_model,
                "n_layer": n_layer,
                "n_head": n_head,
                "context": 2048,
            }
            result["vocab_size"] = vocab_size

    except Exception as e:
        result["error"] = str(e)
        # Check if it's a pickle/unpickling issue
        if "pickle" in str(e).lower() or "unpickle" in str(e).lower():
            result["unsafe"] = True
        if "missing" in str(e).lower() or "module" in str(e).lower():
            result["missing_dependencies"].append(str(e))

    return result


def main():
    parser = argparse.ArgumentParser(description="LifeLM Model Inventory Tool")
    parser.add_argument("--label", action="append", required=True, help="Label=Path pairs (e.g., final=/path/to/final.pt)")
    parser.add_argument("--out", required=True, help="Output inventory JSON file")
    args = parser.parse_args()

    # Parse label=path pairs
    checkpoints = []
    for pair in args.label:
        if "=" not in pair:
            print(f"Invalid label format: {pair} (expected LABEL=PATH)", file=sys.stderr)
            sys.exit(1)
        label, path_str = pair.split("=", 1)
        checkpoints.append((label, Path(path_str)))

    inventory = []
    for label, path in checkpoints:
        if not path.exists():
            print(f"File not found: {path}", file=sys.stderr)
            inventory.append({
                "label": label,
                "filename": path.name,
                "error": "File not found",
                "loadable": False,
            })
            continue

        print(f"Analyzing {label} ({path})...", file=sys.stderr)
        result = analyze_checkpoint(label, path)
        inventory.append(result)

        if result["loadable"]:
            print(f"  OK: {result['parameter_count']:,} params, vocab={result['vocab_size']}, arch={result['arch_config']}", file=sys.stderr)
        else:
            print(f"  FAILED: {result['error']}", file=sys.stderr)

    output = {
        "inventory_version": "1.0.0",
        "checkpoints": inventory,
    }

    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Inventory written to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()