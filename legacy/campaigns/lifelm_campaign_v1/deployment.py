"""Validation functions embedded verbatim in the standalone Kaggle notebook."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from zipfile import ZipFile

REQUIRED_CONFIGS = {"gpu-preflight": "full", "gpu-lora-preflight": "lora"}
GIB = 1024 ** 3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_without_duplicates(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=unique)


def authenticated_receipt(raw, receipt_sha, manifest_sha, base_sha, expected_members):
    require(hashlib.sha256(raw).hexdigest() == receipt_sha, "Bundle receipt SHA-256 mismatch")
    receipt = json_without_duplicates(raw)
    require(isinstance(receipt, dict) and len(receipt) == expected_members, "Wrong bundle receipt member count")
    for name, digest in receipt.items():
        path = PurePosixPath(name)
        require(name and not path.is_absolute() and ".." not in path.parts and path.as_posix() == name
                and name != "bundle_receipt.json" and "\\" not in name
                and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest),
                f"Invalid bundle member: {name}")
    require(receipt.get("data/manifest.json") == manifest_sha, "Receipt does not match pinned dataset manifest")
    require(receipt.get("weights/best_model.pt") == base_sha, "Receipt does not match pinned Base")
    return receipt


def mounted_payload(root, name):
    source = root.joinpath(*PurePosixPath(name).parts)
    require(source.is_file() and source.resolve() == source and source.is_relative_to(root),
            f"Missing or unsafe extracted member: {name}")
    return source


def select_mount(input_root, zip_name, explicit=None):
    root = input_root.resolve(strict=True)
    if explicit is None:
        archives = sorted(root.rglob(zip_name))
        if archives:
            matches = archives
        else:
            matches = sorted(path.parent for path in root.rglob("bundle_receipt.json"))
        require(len(matches) == 1, "Expected one bundle ZIP or extracted receipt directory. Set BUNDLE_INPUT to disambiguate.")
        path = matches[0]
    else:
        path = Path(explicit)
    resolved = path.resolve(strict=True)
    require(resolved.is_relative_to(root) and (resolved.is_dir() or resolved.is_file()),
            "Bundle must be mounted under the notebook input directory")
    return resolved


def stage_bundle(input_root, project, zip_name, archive_sha, receipt_sha, manifest_sha, base_sha,
                 expected_members, explicit=None):
    source = select_mount(input_root, zip_name, explicit)
    require(not project.exists(), "Scratch project already exists. Start a fresh session or choose a new PROJECT path.")
    project.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".lifelm-verify-", dir=project.parent) as temp:
        staged = Path(temp) / "payload"
        staged.mkdir()

        def stage(receipt_raw, copy_member):
            receipt = authenticated_receipt(receipt_raw, receipt_sha, manifest_sha, base_sha, expected_members)
            for name, expected in receipt.items():
                destination = staged / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                copy_member(name, destination)
                require(sha256(destination) == expected, f"Bundle payload SHA-256 mismatch: {name}")
            (staged / "bundle_receipt.json").write_bytes(receipt_raw)
            require(sha256(staged / "data/manifest.json") == manifest_sha, "Dataset manifest SHA-256 mismatch")
            staged.rename(project)
            return len(receipt)

        if source.is_file():
            require(sha256(source) == archive_sha, "Intact ZIP SHA-256 mismatch")
            with ZipFile(source) as archive:
                members = archive.namelist()
                raw = archive.read("bundle_receipt.json")
                receipt = authenticated_receipt(raw, receipt_sha, manifest_sha, base_sha, expected_members)
                require(len(members) == len(receipt) + 1 and set(members) == receipt.keys() | {"bundle_receipt.json"},
                        "ZIP member names differ from authenticated receipt")

                def copy_member(name, destination):
                    with archive.open(name) as payload, destination.open("xb") as output:
                        shutil.copyfileobj(payload, output)
                count = stage(raw, copy_member)
            layout = "intact ZIP"
        else:
            raw = mounted_payload(source, "bundle_receipt.json").read_bytes()

            def copy_member(name, destination):
                shutil.copyfile(mounted_payload(source, name), destination)
            count = stage(raw, copy_member)
            layout = "extracted directory"
    return {"layout": layout, "source": str(source), "verified_members": count,
            "bundle_receipt_sha256": receipt_sha, "manifest_sha256": manifest_sha, "base_sha256": base_sha}


def validate_arms(mode, arms, count, updates, resume, warm_start):
    require(mode in ("preflight", "train") and arms, "Select a mode and at least one arm")
    require(all(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]+", name)
                and isinstance(config, str) and re.fullmatch(r"[A-Za-z0-9_-]+", config)
                and type(gpu) is int and 0 <= gpu < count for name, config, gpu in arms),
            "Invalid arm name, configuration or assigned CUDA device")
    require(len({row[0] for row in arms}) == len({row[2] for row in arms}) == len(arms),
            "Arm names and CUDA devices must be distinct")
    if mode == "preflight":
        require(Counter(row[1] for row in arms) == Counter(REQUIRED_CONFIGS.keys()),
                "Preflight needs both the full and LoRA GPU arms")
        require(type(updates) is int and updates >= 3, "Preflight needs at least three applied updates per arm")
        require(not resume and not warm_start, "Preflight arms must start fresh from the pinned Base")


def validate_preflight_config(name, original, effective):
    for key in ("mode", "replay_ce", "replay_kl", "eos_weight", "length_power"):
        require(effective.get(key) == original.get(key), f"Preflight training objective changed: {key}")
    require(effective["mode"] == REQUIRED_CONFIGS[name]
            and effective["replay_ce"] > 0 and effective["replay_kl"] > 0
            and effective.get("precision", "fp16") == "fp16",
            "Preflight requires FP16, replay CE and Base KL in both arms")


def audit_updates(metrics, required, include_replay):
    require(metrics and metrics[-1]["event"] == "end" and not metrics[-1]["signals"], "Missing clean end event")
    updates = [row for row in metrics if row["event"] == "update"]
    require(updates and all(type(row["applied"]) is bool for row in updates), "Missing or malformed updates")
    applied = [row for row in updates if row["applied"]]
    require(len(applied) >= required and applied, f"Finite applied updates below required count ({required})")
    if required:
        require([row["attempt"] for row in updates] == list(range(1, len(updates) + 1))
                and [row["updates"] for row in applied] == list(range(1, len(applied) + 1))
                and metrics[-1]["attempt"] == len(updates) and metrics[-1]["updates"] == len(applied)
                and metrics[-1]["skips"] == len(updates) - len(applied),
                "Fresh preflight journal counters disagree")
    fields = ["instruction_loss", "answer_nll", "eos_nll", "grad_norm", "lr", "scale", "seconds"]
    if include_replay:
        fields += ["replay_nll", "replay_kl"]
    for row in applied:
        require(all(type(row.get(key)) in (int, float) and math.isfinite(row[key]) for key in fields)
                and row["scale"] > 0 and row["seconds"] > 0
                and (not include_replay or row["replay_targets"] > 0), "Nonfinite or incomplete applied update")
    return updates, applied


def check_headroom(updates, initial, samples):
    caps = [("peak_cuda_reserved", "reserved"), ("peak_cuda_allocated", "allocated")]
    peaks = {}
    for key, label in caps:
        require(all(type(row[key]) is int and row[key] > 0 for row in updates), f"Missing GPU {label} counts")
        peaks[label] = max(row[key] for row in updates)
    total = initial["total_bytes"]
    require(total > 0 and 0 < initial["free_bytes"] <= total and peaks["allocated"] <= peaks["reserved"] <= total,
            "Inconsistent GPU memory counters")
    in_process = [row["free_bytes"] for row in samples if row["arm_running"]]
    require(in_process and all(0 <= free <= total for free in in_process), "Missing valid in-run GPU memory samples")
    minimum = max(2 * GIB, math.ceil(.15 * total))
    estimated_free = initial["free_bytes"] - peaks["reserved"]
    sampled_free = min(in_process)
    result = {"total_bytes": total, "available_before_bytes": initial["free_bytes"],
              "peak_allocated_bytes": peaks["allocated"], "peak_reserved_bytes": peaks["reserved"],
              "in_run_sample_count": len(in_process), "min_sampled_free_bytes": sampled_free,
              "free_after_peak_reserved_estimate_bytes": estimated_free,
              "required_headroom_bytes": minimum}
    result["pass"] = min(sampled_free, estimated_free) >= minimum
    return result


def verified_checkpoint(path, expected, torch):
    require(path.is_file() and sha256(path) == expected, f"Checkpoint SHA-256 mismatch: {path.name}")
    with ZipFile(path) as archive:
        require(archive.testzip() is None, f"Checkpoint CRC check failed: {path.name}")
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def overall_status(verified, errors, preflight):
    configs = Counter(record["configuration"] for record in verified.values())
    required_present = not preflight or configs == Counter(REQUIRED_CONFIGS.keys())
    return "PASS" if required_present and verified and not errors and all(
        record["status"] == "PASS" for record in verified.values()
    ) else "FAIL"


def verify_recovery(directory, latest, metrics, manifest_sha, base_sha, torch, preflight):
    name = latest["file"]
    require(isinstance(name, str) and re.fullmatch(r"resume-[0-9]{8}\.pt", name), "Unsafe recovery pointer")
    matching = [row for row in metrics if row["event"] == "checkpoint" and row.get("file") == name]
    require(matching and matching[-1]["sha256"] == latest["sha256"], "Recovery pointer disagrees with journal")
    path = directory / name
    require(path.is_file() and path.stat().st_size == matching[-1]["bytes"], "Recovery file size mismatch")
    payload = verified_checkpoint(path, latest["sha256"], torch)
    identity, progress = payload["identity"], payload["progress"]
    require(payload["version"] == 1 and identity["manifest_sha256"] == manifest_sha
            and identity["base_sha256"] == base_sha, "Recovery lineage mismatch")
    require(progress["attempts"] == int(path.stem.split("-")[1])
            and progress["updates"] == matching[-1]["attempt"] - progress["skips"],
            "Recovery step counters disagree")
    require(payload["model"] and payload["optimizer"]["state"] and payload["rng"]["cpu"].numel()
            and payload["scheduler"]["last_epoch"] == progress["updates"], "Incomplete recovery state")
    if preflight:
        require(identity["start_sha256"] == base_sha and identity["config"]["precision"] == "fp16"
                and payload["scaler"] and payload["rng"]["cuda"].numel()
                and progress["attempts"] == metrics[-1]["attempt"] and progress["updates"] == metrics[-1]["updates"],
                "Incomplete FP16 recovery boundary")
    return identity, progress


def verify_exports(directory, native, identity, progress, preflight, torch):
    exports = {}
    for path in sorted(directory.glob("*.pt")):
        if path.name.startswith("resume-"):
            continue
        record = json.loads(path.with_suffix(".json").read_text())
        require(record["file"] == path.name and path.stat().st_size == record["bytes"],
                f"Invalid native export sidecar: {path.name}")
        payload = verified_checkpoint(path, record["sha256"], torch)
        state = payload["model"]
        require(state.keys() == native["model"].keys()
                and payload["model_config"] == native["model_config"]
                and payload["base_sha256"] == identity["base_sha256"]
                and payload["posttrain_identity"] == identity
                and payload["step"] == record["updates"] and 0 < record["updates"] <= progress["updates"],
                f"Native export lineage or keys mismatch: {path.name}")
        require(all(t.dtype == ref.dtype == torch.float32 and t.shape == ref.shape and torch.isfinite(t).all().item()
                    for name, t in state.items() for ref in (native["model"][name],)),
                f"Native export has non-finite tensors or differing shapes: {path.name}")
        exports[path.name] = record
    if preflight:
        require(any(name in exports and exports[name]["updates"] == progress["updates"]
                    for name in ("preflight.pt", "final.pt")), "Missing native export at the preflight recovery boundary")
    return exports
