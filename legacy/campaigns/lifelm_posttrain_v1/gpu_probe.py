"""Record attention dispatch and backward on the assigned CUDA device."""

import argparse
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile

from .checkpoint import atomic_json
from lifelm_v02_week_3.transformer import TransformerBlock, build_rope_tables


def probe(device, backend, positions, batch_size):
    torch.cuda.set_device(device)
    torch.manual_seed(9513)
    block = TransformerBlock(640, 10).to(device)
    tables = tuple(tensor.to(device) for tensor in build_rope_tables(2048, 64))
    inputs = torch.randn(batch_size, positions, 640, device=device, requires_grad=True)
    modes = {"auto": [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                      SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH],
             "efficient": [SDPBackend.EFFICIENT_ATTENTION]}
    with profile(activities=[ProfilerActivity.CPU]) as measurement:
        with sdpa_kernel(modes[backend]), torch.autocast("cuda", dtype=torch.float16):
            output = block(inputs, rope_tables=tables)
            loss = output.float().square().mean()
        loss.backward()
        torch.cuda.synchronize(device)
    if not torch.isfinite(inputs.grad).all().item():
        raise FloatingPointError("Non-finite attention-path gradient")
    ops = sorted({item.key for item in measurement.key_averages()
                  if "attention" in item.key.lower() or "scaled_dot" in item.key.lower()})
    return {"device": str(device), "gpu": torch.cuda.get_device_name(device),
            "capability": torch.cuda.get_device_capability(device), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "requested": backend,
            "positions": positions, "batch_size": batch_size, "operators": ops,
            "peak_allocated": torch.cuda.max_memory_allocated(device),
            "peak_reserved": torch.cuda.max_memory_reserved(device)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("auto", "efficient"), default="auto")
    parser.add_argument("--positions", type=int, default=234)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    atomic_json(args.out, probe(torch.device(args.device), args.backend, args.positions, args.batch_size))
