"""Atomic, bounded recovery checkpoints and native inference exports."""

import json
import os
from pathlib import Path
import random
from uuid import uuid4

import torch

from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, file_sha256, verify_sha256
from lifelm_v02_week_3.transformer import LifeLMGPT
from .objectives import native_state

MODEL_CONFIG = {"vocab_size": 16384, "d_model": 640, "num_heads": 10,
                "transformer_blocks": 16, "context_length": 2048}


def atomic_write(path, write):
    pending = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with pending.open("xb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(path)
        folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
    finally:
        pending.unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_write(path, lambda stream: stream.write(
        (json.dumps(value, allow_nan=False, indent=2) + "\n").encode()))


def atomic_torch(path, value):
    atomic_write(path, lambda stream: torch.save(value, stream))


def starting_weights(path, expected, allow_candidate):
    verify_sha256(path, expected)
    payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if payload["model_config"] != MODEL_CONFIG:
        raise ValueError("Checkpoint does not match the frozen LifeLM architecture")
    if expected != CHECKPOINT_SHA256 and (not allow_candidate or payload.get("base_sha256") != CHECKPOINT_SHA256
                                         or type(payload.get("step")) is not int or payload["step"] < 1):
        raise ValueError("Expected frozen Base, or explicit warm-start with matched Base lineage")
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all().item() for t in payload["model"].values()):
        raise ValueError("Expected finite FP32 starting parameters")
    return payload["model"]


def capture_rng(device):
    rng = {"python": random.getstate(), "cpu": torch.random.get_rng_state()}
    if device.type == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state(device)
    return rng


def restore_rng(rng, device):
    random.setstate(rng["python"])
    torch.random.set_rng_state(rng["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)


def save_recovery(directory, model, optimizer, scheduler, scaler, progress, identity, device):
    path = directory / f"resume-{progress['attempts']:08d}.pt"
    atomic_torch(path, {"version": 1, "identity": identity, "progress": progress,
                       "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                       "rng": capture_rng(device)})
    digest = file_sha256(path)
    atomic_json(directory / "latest.json", {"file": path.name, "sha256": digest})
    for old in sorted(directory.glob("resume-????????.pt"))[:-2]:
        old.unlink()
    return {"file": path.name, "sha256": digest, "bytes": path.stat().st_size}


def restore(directory, model, optimizer, scheduler, scaler, identity, device):
    receipt = json.loads((directory / "latest.json").read_text())
    path = directory / receipt["file"]
    if path.parent != directory or not path.name.startswith("resume-"):
        raise ValueError("Invalid recovery pointer")
    verify_sha256(path, receipt["sha256"])
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if saved["version"] != 1 or saved["identity"] != identity:
        raise ValueError("Exact resume requires identical code, data, software, accelerator class and configuration")
    model.load_state_dict(saved["model"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    scaler.load_state_dict(saved["scaler"])
    restore_rng(saved["rng"], device)
    return saved["progress"]


def export(directory, name, model, progress, identity):
    path = directory / f"{name}.pt"
    weights = native_state(model)
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all().item() for t in weights.values()):
        raise FloatingPointError("Export contains invalid tensors")
    # Shape/key validation without allocating a second copy of the model.
    with torch.device("meta"):
        expected = LifeLMGPT(model.config).state_dict()
    if weights.keys() != expected.keys() or any(weights[k].shape != v.shape for k, v in expected.items()):
        raise ValueError("Export is incompatible with the native model")
    atomic_torch(path, {"model": weights, "model_config": model.config,
                        "base_sha256": CHECKPOINT_SHA256, "step": progress["updates"],
                        "train_size": identity["train_size"], "posttrain_identity": identity,
                        "posttrain_progress": progress})
    atomic_json(path.with_suffix(".json"), {"file": path.name, "sha256": file_sha256(path),
                                           "bytes": path.stat().st_size, "updates": progress["updates"]})
    return path
