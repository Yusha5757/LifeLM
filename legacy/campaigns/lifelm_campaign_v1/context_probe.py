"""Measure 4K or 8K FP16 training feasibility with a temporary position-interpolation wrapper."""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint as recompute

from lifelm_posttrain_v1 import checkpoint
from lifelm_posttrain_v1.objectives import TrainingModel


def run(base, device, length):
    torch.cuda.set_device(device)
    torch.manual_seed(44091)
    model = TrainingModel({**checkpoint.MODEL_CONFIG, "context_length": length})
    model.load_state_dict(checkpoint.starting_weights(base, checkpoint.CHECKPOINT_SHA256, False), strict=True)
    model.to(device)
    # Fixed linear PI in this ephemeral branch. The checkpoint and native implementation remain unchanged.
    freq = 10000.0 ** (-torch.arange(0, 64, 2, device=device).float() / 64)
    pos = torch.arange(length, device=device).float() * (2048 / length)
    angles = torch.outer(pos, freq)
    tables = angles.cos(), angles.sin()
    optim = torch.optim.AdamW(model.parameters(), lr=1e-6, fused=True)
    scale = torch.amp.GradScaler("cuda", init_scale=1024)
    x = torch.randint(1, 16384, (1, length + 1), device=device)
    free_before, total = torch.cuda.mem_get_info(device)
    torch.cuda.reset_peak_memory_stats(device)
    timings = []
    for _ in range(3):
        start = time.monotonic()
        optim.zero_grad(set_to_none=True)
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]), torch.autocast("cuda", dtype=torch.float16):
            hidden = model.token_embedding(x[:, :-1])
            for block in model.blocks:
                hidden = recompute(block, hidden, rope_tables=tables, use_reentrant=False)
            output = model.lm_head(model.final_norm(hidden[:, -32:]))
            loss = F.cross_entropy(output.reshape(-1, 16384), x[:, -32:].reshape(-1))
        # Checkpointed backward must remain on the requested kernel too.
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            scale.scale(loss).backward()
        scale.unscale_(optim)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        previous = scale.get_scale()
        scale.step(optim)
        scale.update()
        torch.cuda.synchronize(device)
        if not torch.isfinite(loss) or not torch.isfinite(norm) or scale.get_scale() < previous:
            raise FloatingPointError("Nonfinite long-context probe")
        timings.append(time.monotonic() - start)
    reserved = torch.cuda.max_memory_reserved(device)
    headroom = free_before - reserved
    return {"positions": length, "capacity_probe_only": True, "applied_updates": 3, "seconds": timings,
            "peak_reserved_bytes": reserved, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "total_bytes": total, "estimated_free_bytes": headroom,
            "headroom_pass": headroom >= max(2*1024**3, round(.15*total)), "forced_backend": "efficient SDPA",
            "projection_targets": 32, "kernel_state": "tested only if this receipt exists"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--device", required=True)
    p.add_argument("--length", required=True, type=int, choices=(4096, 8192))
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    checkpoint.atomic_json(args.out, run(args.base, torch.device(args.device), args.length))
