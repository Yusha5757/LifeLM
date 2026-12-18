"""Verify a merged native export and exercise the existing FP32 and INT8 inference path."""

import argparse
import json
from pathlib import Path
import time

import torch

from lifelm_v02_week_3.inference.engine import generate_text
from lifelm_v02_week_3.inference.load_model import TOKENIZER_SHA256, file_sha256, load_assets
from lifelm_v02_week_3.inference.quantization import load_quantized_model, quantize_model_dynamic, save_quantized_model
from lifelm_v02_week_3.transformer import LifeLMGPT
from .checkpoint import CHECKPOINT_SHA256, MODEL_CONFIG, atomic_json


@torch.inference_mode()
def verify(path, digest, tokenizer_path, quantized_path):
    model, tokenizer, config, eos = load_assets(path, tokenizer_path, expected_checkpoint_hash=digest)
    checkpoint = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if config != MODEL_CONFIG or checkpoint["base_sha256"] != CHECKPOINT_SHA256 or checkpoint["step"] < 1:
        raise ValueError("Unexpected export identity")
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all().item() for t in model.state_dict().values()):
        raise ValueError("Invalid native tensors")
    quantized = quantize_model_dynamic(model)
    save_quantized_model(quantized, quantized_path, digest, TOKENIZER_SHA256)
    reloaded = load_quantized_model(quantized_path, LifeLMGPT)
    settings = {"eos_id": eos, "temperature": 0., "top_p": 1., "max_new_tokens": 20}
    samples = []
    for text in ("Question: Name one use of a notebook.\nAnswer:",
                 "Problem: Give the product of 14 and 3.\n\nSolution:",
                 "Evidence:\n[1] The case contains wax.\n\nQuestion: What is in the case?\nAnswer:"):
        ids = tokenizer.encode(text).ids
        inputs = torch.tensor([ids])
        logits = model(inputs, last_token_only=True)
        cached, _ = model(inputs, last_token_only=True, use_cache=True)
        torch.testing.assert_close(logits, cached, rtol=1e-4, atol=1e-5)
        a = generate_text(model, ids, tokenizer, **settings)
        b = generate_text(model, ids, tokenizer, use_optimized=True, **settings)
        if a != b:
            raise ValueError("Greedy FP32 dense and cached generations differ on a smoke prompt")
        started = time.monotonic()
        int8 = generate_text(reloaded, ids, tokenizer, use_optimized=True, **settings)
        int8_time = time.monotonic() - started
        q_logits = reloaded(inputs, last_token_only=True)
        torch.testing.assert_close(quantized(inputs, last_token_only=True), q_logits, atol=0, rtol=0)
        samples.append({"prompt": text, "fp32": b, "int8": int8, "int8_wall_seconds": int8_time,
                        "peak_abs_fp32_logit_error": float((logits - cached).abs().max()),
                        "mean_abs_int8_logit_error": float((logits - q_logits).abs().mean()),
                        "fp32_int8_same_token_ids": b[1] == int8[1]})
    return {"export_sha256": digest, "export_bytes": path.stat().st_size,
            "native_parameters": sum(p.numel() for p in model.parameters()),
            "quantized_sha256": file_sha256(quantized_path), "int8_bytes": quantized_path.stat().st_size,
            "quantization_backend": torch.backends.quantized.engine, "samples": samples,
            "torch": str(torch.__version__)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--int8", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    atomic_json(args.receipt, verify(args.export, args.sha256, args.tokenizer, args.int8))
