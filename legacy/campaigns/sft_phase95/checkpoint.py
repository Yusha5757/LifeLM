"""Exclusive checkpoint writes and optimizer-boundary resume state."""

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

import torch

from .trainer import Progress

FORMAT = "lifelm-v02-sft-state-v1"


def plan_digest(examples, plan):
    hasher = hashlib.sha256()
    for update in plan:
        batches = [[examples[i].id for i in batch] for batch in update.batches]
        hasher.update(json.dumps([update.epoch, update.milestone, batches],
                                 separators=(",", ":")).encode())
        hasher.update(b"\n")
    return hasher.hexdigest()


def rng_state(device):
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def save_checkpoint(path, model, optimizer, scheduler, scaler, progress, identity, device):
    """Write fully, then publish by an exclusive hard link on the same filesystem."""
    path = Path(path)
    state = {
        "format": FORMAT,
        "model_config": model.config,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "progress": asdict(progress),
        "identity": identity,
        "rng": rng_state(device),
    }
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink()


def checkpoint_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != FORMAT:
        raise ValueError("Expected a native SFT checkpoint")
    progress = Progress(**state["progress"])
    if (min(asdict(progress).values()) < 0
            or progress.attempted_updates != progress.successful_updates + progress.skipped_updates
            or state["scheduler"]["last_epoch"] != progress.successful_updates):
        raise ValueError("Inconsistent checkpoint progress or schedule")
    return state


def load_resume(path, model, optimizer, scheduler, scaler, identity, device):
    state = checkpoint_state(path)
    if state["identity"] != identity or state["model_config"] != model.config:
        raise ValueError("Resume requires identical assets, update order, settings and runtime")
    progress = Progress(**state["progress"])
    if progress.attempted_updates > identity["planned_attempts"]:
        raise ValueError("Checkpoint cursor is past the end of the update plan")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["rng"]["python"])
    torch.set_rng_state(state["rng"]["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["rng"]["cuda"], device)
    return progress
