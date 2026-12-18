"""Atomic checkpoints, exact resume and safe rollback.

Every payload contains model, optimizer, scheduler, scaler, per-rank RNG,
sampler/reuse state, controller state and campaign counters.  Recovery files
rotate; durable retention-safe files never rotate; milestones are permanent.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import copy
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


FORMAT = "fcl03-checkpoint-2"
DISK_CAP = 5_000_000_000


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path: Path, write) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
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


def atomic_json(path: Path, value: dict) -> None:
    atomic_write(path, lambda stream: stream.write(
        (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()))


class CheckpointBudgetError(OSError):
    pass


class LimitedStream:
    def __init__(self, stream, limit):
        self.stream = stream
        self.limit = limit

    def write(self, data):
        size = memoryview(data).nbytes
        if self.stream.tell() + size > self.limit:
            raise CheckpointBudgetError("checkpoint exceeds available atomic-write space")
        return self.stream.write(data)

    def flush(self):
        self.stream.flush()


def atomic_torch(path: Path, value, limit=None) -> None:
    atomic_write(path, lambda stream: torch.save(
        value, stream if limit is None else LimitedStream(stream, limit)))


def starting_weights(path, expected_sha256, model_config):
    if file_sha256(path) != expected_sha256:
        raise ValueError("Starting checkpoint SHA-256 mismatch")
    payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if payload.get("model_config") != model_config:
        raise ValueError("Starting checkpoint architecture mismatch")
    from .model import LifeLMGPT
    with torch.device("meta"):
        expected = LifeLMGPT(model_config).state_dict()
    state = payload["model"]
    if state.keys() != expected.keys() or any(
            state[name].shape != value.shape or state[name].dtype != torch.float32
            or not torch.isfinite(state[name]).all().item() for name, value in expected.items()):
        raise ValueError("Starting checkpoint parameters must match the frozen finite FP32 model")
    return state



def weights_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name]
        if not torch.is_tensor(tensor):
            continue
        array = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(tuple(array.shape)).encode())
        digest.update(array.numpy().tobytes())
    return digest.hexdigest()


def rng_state(device: torch.device) -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "cpu": torch.random.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["cpu"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)


def gather_rng(device: torch.device) -> list:
    if dist.is_initialized():
        holder = [None] * dist.get_world_size()
        dist.all_gather_object(holder, rng_state(device))
        return holder
    return [rng_state(device)]


class CheckpointManager:
    def __init__(self, root: Path, model, optimizer, scheduler_state, scaler,
                 identity, rank: int, world: int, device: torch.device,
                 base_sha256=None, disk_cap=DISK_CAP, budget_root=None):
        self.root = Path(root)
        self.recovery = self.root / "recovery_rolling"
        self.durable = self.root / "recovery_safe"
        self.milestones = self.root / "milestones"
        self.final = self.root / "final_candidates"
        for folder in (self.recovery, self.durable, self.milestones, self.final):
            folder.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.optimizer = optimizer
        self.scheduler_state = scheduler_state
        self.scaler = scaler
        self.identity = identity
        self.rank = rank
        self.world = world
        self.device = device
        self.last_receipt: dict | None = None
        self.base_sha256 = base_sha256
        self.disk_cap = disk_cap
        self.budget_root = Path(budget_root) if budget_root is not None else None

    def _model_state(self) -> dict:
        module = self.model.module if hasattr(self.model, "module") else self.model
        return {name: tensor.detach().cpu().float() for name, tensor in module.state_dict().items()}

    def _payload(self, kind: str, tag: str, sampler, replay, prose, controller,
                 progress: dict, all_rng) -> dict:
        state = self._model_state()
        payload = {
            "format": FORMAT,
            "kind": kind,
            "tag": tag,
            "identity": self.identity,
            "created_unix": time.time(),
            "model": state,
            "model_config": (self.model.module if hasattr(self.model, "module") else self.model).config,
            "weights_sha256": weights_digest(state),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler_state,
            "scaler": self.scaler.state_dict(),
            "rng": all_rng,
            "sampler": sampler.state() if sampler is not None else None,
            "replay": replay.state() if replay is not None else None,
            "prose": prose.state() if prose is not None else None,
            "controller": controller.state_dict() if controller is not None else None,
            "progress": progress,
            "world_size": self.world,
        }
        return payload

    def _available(self):
        if self.budget_root is not None:
            files = self.budget_root.rglob("*")
        else:
            files = (p for directory in (self.recovery, self.durable, self.milestones, self.final)
                     for p in directory.iterdir())
        measured = sum(p.stat().st_size for p in files if p.is_file() and not p.is_symlink())
        return min(self.disk_cap - measured, shutil.disk_usage(self.root).free) - 2048

    def _store(self, path, payload, allow_prune=False):
        try:
            atomic_torch(path, payload, limit=self._available())
        except CheckpointBudgetError:
            rolling = sorted(self.recovery.glob("resume-*.pt"), key=lambda p: p.stat().st_mtime_ns)
            if not allow_prune or len(rolling) < 2:
                raise
            rolling[0].unlink()
            rolling[0].with_suffix(".json").unlink(missing_ok=True)
            atomic_torch(path, payload, limit=self._available())

    def save(self, kind: str, tag: str, sampler=None, replay=None, prose=None,
             controller=None, progress: dict | None = None, keep: int | None = None,
             *, expected_weights_sha256: str | None = None) -> dict:
        if kind not in ("recovery", "durable"):
            raise ValueError("Use export for an inference-only checkpoint")
        all_rng = gather_rng(self.device)
        receipt = None
        if self.rank == 0:
            try:
                payload = self._payload(kind, tag, sampler, replay, prose, controller,
                                        progress or {}, all_rng)
                if expected_weights_sha256 is not None and payload["weights_sha256"] != expected_weights_sha256:
                    raise ValueError("Startup recovery weights do not match authenticated Base")
                directory = self.recovery if kind == "recovery" else self.durable
                versioned_durable = kind == "durable" and self.budget_root is not None
                if kind == "recovery":
                    path = directory / f"resume-{tag}.pt"
                elif versioned_durable:
                    path = directory / f"durable-{tag}-{time.time_ns()}.pt"
                else:
                    path = directory / "safe_best.pt"
                self._store(path, payload, allow_prune=True)
                receipt = {"path": str(path), "file": path.name, "sha256": file_sha256(path),
                           "bytes": path.stat().st_size, "weights_sha256": payload["weights_sha256"],
                           "kind": kind, "tag": tag}
                atomic_json(path.with_suffix(".json"), receipt)
                if kind == "recovery":
                    atomic_json(directory / "latest.json", receipt)
                    rolling = sorted(directory.glob("resume-*.pt"), key=lambda p: p.stat().st_mtime_ns)
                    for old in rolling[:-2]:
                        old.unlink()
                        old.with_suffix(".json").unlink(missing_ok=True)
                elif versioned_durable:
                    atomic_json(directory / "safe_best.json", receipt)
                    for old in directory.glob("durable-*.pt"):
                        if old != path:
                            old.unlink()
                            old.with_suffix(".json").unlink(missing_ok=True)
            except Exception as exc:
                receipt = {"error": f"{type(exc).__name__}: {exc}"}
        if dist.is_initialized():
            holder = [receipt]
            dist.broadcast_object_list(holder, src=0)
            receipt = holder[0]
        if "error" in receipt:
            raise CheckpointBudgetError(receipt["error"])
        self.last_receipt = receipt
        return receipt

    def export(self, tag, progress, *, final=False):
        if self.rank != 0:
            raise RuntimeError("Native export is written by rank zero")
        module = self.model.module if hasattr(self.model, "module") else self.model
        state = self._model_state()
        from .model import LifeLMGPT
        with torch.device("meta"):
            expected = LifeLMGPT(module.config).state_dict()
        if state.keys() != expected.keys() or any(
                state[name].shape != value.shape or not torch.isfinite(state[name]).all().item()
                for name, value in expected.items()):
            raise ValueError("Native export is incompatible with the frozen FP32 model")
        folder = self.final if final else self.milestones
        path = folder / f"{tag}.pt"
        self._store(path, {"model": state, "model_config": module.config,
                           "base_sha256": self.base_sha256, "step": progress["update"],
                           "posttrain_identity": self.identity, "posttrain_progress": progress},
                    allow_prune=True)
        result = {"path": str(path), "sha256": file_sha256(path), "bytes": path.stat().st_size}
        atomic_json(path.with_suffix(".json"), result)
        return result


def load_checkpoint(path: Path, identity=None, *, verify_file=False) -> dict:
    path = Path(path)
    if verify_file:
        receipt = json.loads(path.with_suffix(".json").read_text())
        if file_sha256(path) != receipt["sha256"]:
            raise ValueError("Checkpoint file SHA-256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if payload.get("format") != FORMAT:
        raise ValueError("unsupported checkpoint format")
    if identity is not None and payload["identity"] != identity:
        raise ValueError("Checkpoint identity does not match this campaign")
    actual = weights_digest(payload["model"])
    if actual != payload["weights_sha256"]:
        raise ValueError("checkpoint weight digest mismatch")
    return payload


def calibration_snapshot(trainer):
    module = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    return {
        "model": {key: value.detach().cpu().clone() for key, value in module.state_dict().items()},
        "optimizer": copy.deepcopy(trainer.optimizer.state_dict()),
        "scaler": copy.deepcopy(trainer.scaler.state_dict()),
        "rng": rng_state(trainer.device),
        "sampler": trainer.sampler.state(), "replay": trainer.replay.state(),
        "prose": trainer.prose.state() if trainer.prose is not None else None,
        "progress": copy.deepcopy(trainer.progress),
        "training_continuation": list(trainer.training_continuation),
        "amp_streak": trainer._amp_streak,
        "context": trainer.context_length,
        "microbatch": trainer.microbatch,
        "nominal_updates": trainer.scheduler.nominal_updates,
    }


def restore_calibration(trainer, snapshot):
    module = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    module.load_state_dict(snapshot["model"], strict=True)
    trainer.optimizer.load_state_dict(copy.deepcopy(snapshot["optimizer"]))
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.scaler.load_state_dict(snapshot["scaler"])
    trainer.sampler.load_state(snapshot["sampler"])
    trainer.replay.load_state(snapshot["replay"])
    if snapshot["prose"] is not None:
        trainer.prose.load_state(snapshot["prose"])
    trainer.progress = copy.deepcopy(snapshot["progress"])
    trainer.training_continuation = list(snapshot["training_continuation"])
    trainer._amp_streak = snapshot["amp_streak"]
    trainer.context_length = snapshot["context"]
    trainer.microbatch = snapshot["microbatch"]
    trainer.scheduler.nominal_updates = snapshot["nominal_updates"]
    restore_rng(snapshot["rng"], trainer.device)


def restore_training_state(payload: dict, model, optimizer, scaler, device) -> dict:
    module = model.module if hasattr(model, "module") else model
    module.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scaler.load_state_dict(payload["scaler"])
    rng = payload["rng"]
    if dist.is_initialized():
        restore_rng(rng[dist.get_rank()], device)
    else:
        restore_rng(rng[0], device)
    return {"scheduler": payload["scheduler"], "progress": payload["progress"],
            "sampler": payload.get("sampler"), "replay": payload.get("replay"),
            "prose": payload.get("prose"), "controller": payload.get("controller")}
