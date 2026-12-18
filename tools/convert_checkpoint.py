#!/usr/bin/env python3
"""
LifeLM Checkpoint Conversion Tool

Usage:
    python tools/convert_checkpoint.py --label ID --src PATH --out DIR [--trust-local-file] --verify

Converts .pt checkpoints to FP32 safetensors with metadata.
Verifies exact parity: tensor equality, logits equality, greedy generation equality.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from lifelm_v02_week_3.transformer import LifeLMGPT
from tokenizers import Tokenizer


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def tensor_identity_hash(state_dict: dict[str, torch.Tensor]) -> str:
    hasher = hashlib.sha256()
    for name in sorted(state_dict.keys()):
        tensor = state_dict[name]
        hasher.update(name.encode())
        hasher.update(str(tensor.dtype).encode())
        hasher.update(str(tuple(tensor.shape)).encode())
        hasher.update(hashlib.sha256(tensor.cpu().numpy().tobytes()).digest())
    return hasher.hexdigest()


def load_checkpoint(path: Path, trust_local_file: bool = False) -> dict[str, Any]:
    """Load checkpoint with safe loading, optional fallback to full unpickling."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        if not trust_local_file:
            raise RuntimeError(f"Safe load failed (use --trust-local-file to allow full unpickling): {e}")
        print(f"WARNING: Falling back to full unpickling for {path}", file=sys.stderr)
        return torch.load(path, map_location="cpu", weights_only=False)


def convert_checkpoint(
    label: str,
    src_path: Path,
    out_dir: Path,
    tokenizer_path: Path,
    source_sha256: str,
    arch_config: dict[str, Any],
    trust_local_file: bool = False,
) -> dict[str, Any]:
    """Convert a single checkpoint to safetensors."""
    print(f"Loading {src_path}...", file=sys.stderr)
    checkpoint = load_checkpoint(src_path, trust_local_file)

    # Extract state dict
    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    # Convert all tensors to FP32
    fp32_state_dict = {k: v.to(torch.float32) for k, v in state_dict.items()}

    # Handle tied weights (lm_head.weight == token_embedding.weight)
    if "lm_head.weight" in fp32_state_dict and "token_embedding.weight" in fp32_state_dict:
        if torch.equal(fp32_state_dict["lm_head.weight"], fp32_state_dict["token_embedding.weight"]):
            # Keep both - safetensors handles shared tensors
            pass

    # Prepare metadata
    metadata = {
        "model_id": label,
        "source_sha256": source_sha256,
        "arch_config": json.dumps(arch_config),
        "format": "safetensors",
        "precision": "fp32",
    }

    # Output filename
    out_filename = f"{label}.safetensors"
    out_path = out_dir / out_filename

    # Save as safetensors
    print(f"Saving to {out_path}...", file=sys.stderr)
    save_file(fp32_state_dict, out_path, metadata=metadata)

    # Verify output
    out_sha256 = file_sha256(out_path)
    out_size = out_path.stat().st_size

    return {
        "label": label,
        "output_filename": out_filename,
        "output_sha256": out_sha256,
        "output_size_bytes": out_size,
        "source_sha256": source_sha256,
        "tensor_identity_hash": tensor_identity_hash(fp32_state_dict),
        "parameter_count": sum(v.numel() for v in fp32_state_dict.values()),
    }


def verify_parity(
    label: str,
    src_path: Path,
    safetensors_path: Path,
    tokenizer_path: Path,
    arch_config: dict[str, Any],
    trust_local_file: bool = False,
) -> dict[str, Any]:
    """Verify exact parity between original and converted checkpoint."""
    print(f"Verifying parity for {label}...", file=sys.stderr)

    # Load original
    orig_checkpoint = load_checkpoint(src_path, trust_local_file)
    if "model" in orig_checkpoint:
        orig_state = orig_checkpoint["model"]
    elif "state_dict" in orig_checkpoint:
        orig_state = orig_checkpoint["state_dict"]
    else:
        orig_state = orig_checkpoint

    # Load converted
    from safetensors.torch import load_file
    conv_state = load_file(str(safetensors_path), device="cpu")

    # 1. Tensor-level equality
    tensor_parity = True
    max_abs_diff = 0.0
    for name in sorted(set(list(orig_state.keys()) + list(conv_state.keys()))):
        if name not in orig_state:
            tensor_parity = False
            print(f"  Missing in original: {name}", file=sys.stderr)
            continue
        if name not in conv_state:
            tensor_parity = False
            print(f"  Missing in converted: {name}", file=sys.stderr)
            continue
        orig_tensor = orig_state[name].to(torch.float32)
        conv_tensor = conv_state[name].to(torch.float32)
        if not torch.equal(orig_tensor, conv_tensor):
            tensor_parity = False
            diff = (orig_tensor - conv_tensor).abs().max().item()
            max_abs_diff = max(max_abs_diff, diff)
            print(f"  Tensor mismatch: {name}, max_abs_diff={diff}", file=sys.stderr)

    # 2. Logit-level parity
    logit_parity = True
    max_logit_diff = 0.0
    try:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        model_config = {
            "vocab_size": arch_config["vocab_size"],
            "d_model": arch_config["d_model"],
            "num_heads": arch_config.get("n_head", arch_config.get("num_heads", 10)),
            "transformer_blocks": arch_config.get("n_layer", arch_config.get("transformer_blocks", 16)),
            "context_length": arch_config.get("context", arch_config.get("context_length", 2048)),
        }

        orig_model = LifeLMGPT(model_config)
        orig_model.load_state_dict(orig_state, strict=True)
        orig_model.eval()

        conv_model = LifeLMGPT(model_config)
        conv_model.load_state_dict(conv_state, strict=True)
        conv_model.eval()

        # Test on 5 fixed token sequences
        test_sequences = [
            [1, 2, 3],
            [10, 20, 30, 40],
            [100, 200],
            [5, 6, 7, 8, 9],
            [42],
        ]

        for seq in test_sequences:
            input_ids = torch.tensor([seq])
            with torch.inference_mode():
                orig_logits = orig_model(input_ids)
                conv_logits = conv_model(input_ids)

            diff = (orig_logits - conv_logits).abs().max().item()
            max_logit_diff = max(max_logit_diff, diff)
            if diff > 0:
                logit_parity = False
                print(f"  Logit mismatch for sequence {seq}: max_abs_diff={diff}", file=sys.stderr)

        # 3. Greedy generation parity
        greedy_parity = True
        greedy_details = []
        for seq in test_sequences:
            input_ids = torch.tensor([seq])
            with torch.inference_mode():
                orig_generated = []
                conv_generated = []
                orig_input = input_ids.clone()
                conv_input = input_ids.clone()
                for _ in range(10):
                    orig_logits = orig_model(orig_input)
                    conv_logits = conv_model(conv_input)
                    orig_next = orig_logits[0, -1].argmax().item()
                    conv_next = conv_logits[0, -1].argmax().item()
                    if orig_next != conv_next:
                        greedy_parity = False
                    orig_generated.append(orig_next)
                    conv_generated.append(conv_next)
                    orig_input = torch.cat([orig_input, torch.tensor([[orig_next]])], dim=1)
                    conv_input = torch.cat([conv_input, torch.tensor([[conv_next]])], dim=1)
                greedy_details.append({
                    "prompt": seq,
                    "orig_generated": orig_generated,
                    "conv_generated": conv_generated,
                    "match": orig_generated == conv_generated,
                })

    except Exception as e:
        print(f"  Parity verification error: {e}", file=sys.stderr)
        logit_parity = False
        greedy_parity = False
        max_logit_diff = -1.0

    return {
        "tensor_parity": tensor_parity,
        "max_tensor_abs_diff": max_abs_diff,
        "logit_parity": logit_parity,
        "max_logit_abs_diff": max_logit_diff,
        "greedy_parity": greedy_parity,
        "greedy_details": greedy_details if 'greedy_details' in locals() else [],
    }


def main():
    parser = argparse.ArgumentParser(description="LifeLM Checkpoint Conversion Tool")
    parser.add_argument("--label", required=True, help="Model label/ID")
    parser.add_argument("--src", required=True, help="Source .pt checkpoint path")
    parser.add_argument("--out", required=True, help="Output directory for safetensors")
    parser.add_argument("--tokenizer", required=True, help="Tokenizer JSON path")
    parser.add_argument("--source-sha256", required=True, help="Source checkpoint SHA-256")
    parser.add_argument("--arch-config", required=True, help="Architecture config JSON")
    parser.add_argument("--trust-local-file", action="store_true", help="Allow full unpickling (DANGEROUS)")
    parser.add_argument("--verify", action="store_true", help="Verify parity after conversion")
    parser.add_argument("--report", help="Output conversion report JSON")

    args = parser.parse_args()

    src_path = Path(args.src)
    out_dir = Path(args.out)
    tokenizer_path = Path(args.tokenizer)
    arch_config = json.loads(args.arch_config)

    if not src_path.exists():
        print(f"Source not found: {src_path}", file=sys.stderr)
        sys.exit(1)
    if not tokenizer_path.exists():
        print(f"Tokenizer not found: {tokenizer_path}", file=sys.stderr)
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Convert
    result = convert_checkpoint(
        label=args.label,
        src_path=src_path,
        out_dir=out_dir,
        tokenizer_path=tokenizer_path,
        source_sha256=args.source_sha256,
        arch_config=arch_config,
        trust_local_file=args.trust_local_file,
    )

    # Verify if requested
    if args.verify:
        safetensors_path = out_dir / result["output_filename"]
        parity = verify_parity(
            label=args.label,
            src_path=src_path,
            safetensors_path=safetensors_path,
            tokenizer_path=tokenizer_path,
            arch_config=arch_config,
            trust_local_file=args.trust_local_file,
        )
        result["verification"] = parity

        if not (parity["tensor_parity"] and parity["logit_parity"] and parity["greedy_parity"]):
            print(f"VERIFICATION FAILED for {args.label}", file=sys.stderr)
            print(f"  Tensor parity: {parity['tensor_parity']} (max_diff={parity['max_tensor_abs_diff']})", file=sys.stderr)
            print(f"  Logit parity: {parity['logit_parity']} (max_diff={parity['max_logit_abs_diff']})", file=sys.stderr)
            print(f"  Greedy parity: {parity['greedy_parity']}", file=sys.stderr)
            sys.exit(1)
        else:
            print(f"VERIFICATION PASSED for {args.label}", file=sys.stderr)

    # Output report
    if args.report:
        with open(args.report, "w") as f:
            json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()