"""Authenticate a committed candidate or export a locally trained native checkpoint."""

import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from lifelm_posttrain_v1.checkpoint import MODEL_CONFIG, atomic_json, atomic_torch, starting_weights
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, file_sha256, verify_sha256
from lifelm_v02_week_3.transformer import LifeLMGPT

from .pilot import BASE


def load_native_state(path, digest):
    state = starting_weights(path, digest, allow_candidate=True)
    with torch.device("meta"):
        expected = LifeLMGPT(MODEL_CONFIG).state_dict()
    if state.keys() != expected.keys() or any(state[key].shape != value.shape for key, value in expected.items()):
        raise ValueError("Native state does not match LifeLM parameter keys and shapes")
    return state


def authenticate(folder, report=None, session=None, require_recovery=False):
    publication = json.loads((folder / "publication.json").read_text())
    if publication.get("matching_boundary") is not True:
        raise ValueError("Candidate publication has no verified boundary")
    record = publication["record"]
    native = folder / "native.pt"
    expected = record["native_sha256"]
    state = load_native_state(native, expected)
    artifact = torch.load(native, weights_only=True, map_location="cpu", mmap=True)
    if (artifact["boundary"] != record["boundary"] or artifact["step"] != record["successful"]
            or artifact["identity"] != record["identity"]):
        raise ValueError("Candidate metadata differs from its publication")
    if report is not None:
        summary = json.loads(report.read_text())
        if session is not None and summary.get("session") != session:
            raise ValueError("Committed report has an unexpected session identifier")
        if not any(item["receipt"] == record and item["relative_dir"] == "candidates/" + folder.name
                   for item in summary["candidates"]):
            raise ValueError("Publication identity not found in the committed report")
    recovery_path = folder / "recovery.pt"
    if require_recovery or recovery_path.is_file():
        verified = verify_sha256(recovery_path, record["recovery_sha256"])
        recovery = torch.load(recovery_path, weights_only=True, map_location="cpu", mmap=True)
        if (recovery["boundary"] != record["boundary"] or recovery["identity"] != record["identity"]
                or recovery["success"] != record["successful"] or recovery["attempt"] != record["attempt"]
                or recovery["scheduler"]["last_epoch"] != recovery["success"]
                or not recovery["optimizer"]["state"] or recovery["totals"] != artifact["totals"]):
            raise ValueError("Recovery does not match the committed optimizer and native boundary")
        for name, actual in state.items():
            if name in recovery["model"]:
                torch.testing.assert_close(actual, recovery["model"][name], rtol=0, atol=0)
            else:
                prefix = name.removesuffix(".weight")
                stored = recovery["model"]
                torch.testing.assert_close(actual, stored[prefix + ".base.weight"] +
                                           2 * (stored[prefix + ".up"] @ stored[prefix + ".down"]),
                                           rtol=2e-6, atol=3e-7)
    else:
        verified = None
    return dict(candidate=folder.name, boundary=record["boundary"], successful_updates=record["successful"],
                native_sha256=expected, recovery_sha256=verified, report_sha256=file_sha256(report) if report else None,
                parameters=sum(value.numel() for value in state.values()))


def export(parent, parent_sha, overlay, out, fraction):
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("Interpolation fraction must be in (0, 1]")
    state = load_native_state(parent, parent_sha)
    patch = torch.load(overlay, weights_only=True, map_location="cpu", mmap=True)
    if (patch["parent_sha256"] != parent_sha or patch["config"] != MODEL_CONFIG
            or not isinstance(patch["step"], int) or patch["step"] <= 0 or not patch["updated"]):
        raise ValueError("Overlay identity does not match the requested checkpoint")
    for name, value in patch["updated"].items():
        previous = state[name]
        if previous.shape != value.shape or value.dtype != torch.float32 or not torch.isfinite(value).all().item():
            raise ValueError(f"Invalid overlay tensor {name}")
        state[name] = value if fraction == 1 else previous.lerp(value, fraction)
    receipt = dict(step=patch["step"], base_sha256=CHECKPOINT_SHA256, parent_sha256=parent_sha,
                   overlay_sha256=file_sha256(overlay), train_delta_fraction=fraction)
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = out.with_suffix(".receipt.json")
    if out.exists() or receipt_path.exists():
        raise FileExistsError(f"Output already exists: {out}")
    with TemporaryDirectory(prefix=".native-export-", dir=out.parent) as temporary:
        work = Path(temporary)
        candidate = work / out.name
        atomic_torch(candidate, dict(model_config=MODEL_CONFIG, model=state, **receipt))
        digest = file_sha256(candidate)
        reloaded = load_native_state(candidate, digest)
        assert all(torch.equal(state[name], value) for name, value in reloaded.items())
        receipt["native_sha256"] = digest
        atomic_json(work / receipt_path.name, receipt)
        os.link(candidate, out)
        os.link(work / receipt_path.name, receipt_path)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    auth = sub.add_parser("authenticate")
    auth.add_argument("folder", type=Path)
    auth.add_argument("--report", type=Path)
    auth.add_argument("--session")
    auth.add_argument("--require-recovery", action="store_true")
    routing = sub.add_parser("export")
    routing.add_argument("overlay", type=Path)
    routing.add_argument("out", type=Path)
    routing.add_argument("--parent", type=Path, default=BASE)
    routing.add_argument("--parent-sha256", default=CHECKPOINT_SHA256)
    routing.add_argument("--fraction", type=float, default=1.0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.mode == "authenticate":
        if args.session and args.report is None:
            parser.error("--session requires --report")
        print(json.dumps(authenticate(args.folder, args.report, args.session, args.require_recovery), indent=2))
    else:
        print(json.dumps(export(args.parent, args.parent_sha256, args.overlay, args.out, args.fraction), indent=2))


if __name__ == "__main__":
    main()
