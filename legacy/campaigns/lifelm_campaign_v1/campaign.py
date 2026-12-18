"""Drive a committed, internet-disabled experiment session on the available GPUs."""

import argparse
from dataclasses import asdict, dataclass, replace
import csv
import json
import math
from pathlib import Path
import re
import shutil
import signal
import statistics
import stat
import subprocess
import sys
import time

import torch

from lifelm_posttrain_v1 import checkpoint
from lifelm_posttrain_v1.data import load_manifest, load_tokenizer, read_rows, verified_path
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, file_sha256, verify_sha256
from . import deployment, policy

GIB = 1024 ** 3
PROJECT = Path(__file__).resolve().parents[1]
LIMIT = 18_000_000_000
ARM_SPACE = 4_300_000_000
SLOT_SPACE = 1_400_000_000


def read(path):
    return json.loads(path.read_text())


def journal_rows(path):
    rows = []
    if path.is_file():
        for raw in path.read_bytes().splitlines():
            try:
                rows.append(json.loads(raw))
            except (ValueError, UnicodeError):
                break
    return rows


def bounded_copy(source, destination, expected):
    if destination.exists():
        verify_sha256(destination, expected)
        return
    verify_sha256(source, expected)
    pending = destination.with_suffix(destination.suffix + ".copying")
    try:
        shutil.copyfile(source, pending)
        verify_sha256(pending, expected)
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)


def classify_failure(log):
    text = log.casefold()
    if "out of memory" in text or "outofmemoryerror" in text:
        return "oom"
    if any(text.count(term) for term in ("no cuda gpus are available", "gpu has fallen off the bus",
                                         "cuda-capable device is busy or unavailable", "device is lost")):
        return "device_lost"
    if any(term in text for term in ("sha-256 mismatch", "lineage mismatch", "invalid starting", "corrupt")):
        return "integrity"
    if "non-finite" in text or "too many consecutive skipped" in text:
        return "numerical"
    return "exited"


def recovery_pointer(directory):
    receipt = read(directory / "latest.json")
    name = receipt["file"]
    if not re.fullmatch(r"resume-[0-9]{8}\.pt", name):
        raise ValueError("Unsafe recovery filename")
    verify_sha256(directory / name, receipt["sha256"])
    return receipt


def storage_bytes(root):
    size = 0
    for path in root.rglob("*"):
        try:
            info = path.stat()
        except FileNotFoundError:
            # A worker can publish or prune an atomic checkpoint during this scan.
            continue
        if stat.S_ISREG(info.st_mode):
            size += info.st_size
    return size


@dataclass
class Job:
    arm: policy.Arm
    gpu: int
    directory: Path
    cfg_path: Path
    log_path: Path
    process: object
    start: float
    batch: int
    preflight: bool = False
    recovered: bool = False
    stopping: str | None = None
    stop_time: float = 0.
    initial_memory: dict | None = None
    samples: list | None = None
    score_history: dict | None = None


class Campaign:
    def __init__(self, args):
        self.args = args
        self.out = args.out.resolve()
        self.out.mkdir(parents=True, exist_ok=False)
        self.runs = self.out / "runs"
        self.models = self.out / "candidates"
        self.runs.mkdir()
        self.models.mkdir()
        self.budget, self.gross_budget = policy.session_budget(args.hours, args.quota_hours, args.charge_factor,
                                                              args.spent_seconds)
        self.started = time.monotonic()
        self.deadline = self.started + self.budget
        self.devices = []
        self.batch = {}
        self.profile = {}
        self.active = {}
        self.snapshots = []
        self.finished = []
        self.attempted = set()
        self.preflight = {}
        self.errors = []
        self.native_reference = None
        self.monitor = {}
        self.external = {}
        self.interrupted = False
        self.backup_rank = None
        self.prior = None
        self.prior_recovery = None
        self.candidate_errors = set()

    def note(self, message, **data):
        event = {"elapsed_seconds": round(time.monotonic() - self.started, 2), "message": message, **data}
        with (self.out / "decisions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)

    def time_left(self):
        return self.deadline - time.monotonic()

    def prepare(self):
        self.manifest = load_manifest(self.args.manifest, self.args.manifest_sha256)
        privacy = self.manifest["privacy"]
        if privacy["raw_pretraining_streams_included"] or privacy["sealed_evaluation_included"]:
            raise ValueError("Privacy gate failed on the authenticated campaign manifest")
        load_tokenizer(self.args.tokenizer)
        verify_sha256(self.args.base, CHECKPOINT_SHA256)
        self.native_reference = torch.load(self.args.base, weights_only=True, map_location="cpu", mmap=True)
        if self.native_reference["model_config"] != checkpoint.MODEL_CONFIG:
            raise ValueError("Frozen Base configuration mismatch")
        self.monitor = {row["id"]: row for row in read_rows(verified_path(self.args.manifest.parent, "monitor.jsonl",
                                                                        self.manifest))}
        self.devices = list(range(min(2, torch.cuda.device_count())))
        if len(self.devices) != 2:
            raise RuntimeError(f"Both GPU preflight arms require two CUDA devices. Found {len(self.devices)}.")
        hardware = {gpu: {"name": torch.cuda.get_device_name(gpu),
                           "capability": torch.cuda.get_device_capability(gpu),
                           "total_bytes": torch.cuda.get_device_properties(gpu).total_memory} for gpu in self.devices}
        self.note("Authenticated inputs and enumerated CUDA devices", devices=hardware, torch=str(torch.__version__),
                  cuda=torch.version.cuda, requested_hours=self.args.hours, quota_hours=self.args.quota_hours,
                  assumed_charge_factor=self.args.charge_factor, training_budget_seconds=self.budget)
        if self.args.prior:
            prior = self.args.prior.resolve(strict=True)
            report = read(prior / "session_report.json")
            if report["status"] not in ("SUCCESS", "PARTIAL"):
                raise ValueError("Prior session output has no committed usable status")
            for candidate in report["candidates"]:
                path = prior / candidate["weights"]
                if not path.resolve().is_relative_to(prior):
                    raise ValueError("Prior candidate escaped its committed output")
                verify_sha256(path, candidate["sha256"])
                self.external[candidate["key"]] = {**candidate, "local_path": str(path)}
            self.prior = prior
            self.prior_recovery = report.get("recovery")
            self.note("Verified mounted previous session shortlist", candidates=list(self.external))

    def storage_available(self):
        represented = storage_bytes(self.out)
        free = shutil.disk_usage(self.out).free
        return min(LIMIT - represented, free - 750_000_000)

    def memory(self, gpu):
        free, total = torch.cuda.mem_get_info(gpu)
        return {"free_bytes": int(free), "total_bytes": int(total)}

    def launch(self, arm, gpu, *, preflight=False, batch=None, resume=None, label=None):
        label = label or arm.name
        batch = batch or arm.microbatch or self.batch.get(gpu, 8)
        directory = resume or self.runs / label
        cfg_path = self.runs / f"{label}.config.json"
        log_path = self.runs / f"{label}.stdout.log"
        seconds = min(self.time_left() - 90, 480 if preflight else 4050)
        if seconds < 120 or self.storage_available() < (SLOT_SPACE if resume else ARM_SPACE):
            raise RuntimeError("Insufficient wall time or storage for another job")
        if preflight:
            hints = {"monitor_per_family": 1, "replay_monitor_windows": 3}
            interval = 125
        else:
            hints = None
            interval = max(40, min(200, round((arm.limit or 600) / 5)))
        if resume:
            if not cfg_path.is_file():
                raise ValueError("Exact resume configuration missing")
            recovery_pointer(directory)
        else:
            checkpoint.atomic_json(cfg_path, arm.config(batch, interval, hints))
        cmd = [sys.executable, "-B", "-m", "lifelm_posttrain_v1.trainer", "preflight" if preflight else "train",
               "--config", str(cfg_path), "--manifest", str(self.args.manifest),
               "--manifest-sha256", self.args.manifest_sha256, "--tokenizer", str(self.args.tokenizer),
               "--base", str(self.args.base), "--device", f"cuda:{gpu}", "--out", str(directory),
               "--max-wall-seconds", str(seconds), "--threads", "2"]
        if preflight:
            cmd.extend(("--stop-after", "8"))
        if resume:
            cmd.append("--resume")
        if arm.parent:
            parent = self.find_candidate(arm.parent)
            verify_sha256(parent["local_path"], parent["sha256"])
            cmd.extend(("--warm-start", "--start", parent["local_path"], "--start-sha256", parent["sha256"]))
        memory = self.memory(gpu) if preflight else None
        with log_path.open("a", encoding="utf-8") as stream:
            process = subprocess.Popen(cmd, cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT)
        job = Job(arm, gpu, directory, cfg_path, log_path, process, time.monotonic(), batch, preflight,
                  resume is not None, initial_memory=memory, samples=[], score_history={})
        self.active[gpu] = job
        self.note("Launched arm", config=asdict(arm), device=gpu, batch=batch, resume=resume is not None,
                  preflight=preflight, wall_ceiling_seconds=seconds, command=cmd)
        return job

    def find_candidate(self, key):
        for candidate in self.snapshots:
            if candidate["key"] == key:
                return candidate
        return self.external[key]

    def stop(self, job, reason):
        if job.stopping is None and job.process.poll() is None:
            job.stopping = reason
            job.stop_time = time.monotonic()
            job.process.terminate()
            self.note("Requested durable stop", arm=job.arm.name, reason=reason)

    def preflight_result(self, job, metrics):
        _, applied = deployment.audit_updates(metrics, 8, True)
        latest = recovery_pointer(job.directory)
        identity, progress = deployment.verify_recovery(job.directory, latest, metrics, self.args.manifest_sha256,
                                                        CHECKPOINT_SHA256, torch, True)
        if identity["config"]["mode"] != job.arm.mode:
            raise ValueError("Preflight parameterization differs from requested arm")
        exports = deployment.verify_exports(job.directory, self.native_reference, identity, progress, True, torch)
        memory = deployment.check_headroom([row for row in metrics if row["event"] == "update"],
                                           job.initial_memory, job.samples)
        if not memory["pass"]:
            raise MemoryError(f"Headroom below {memory['required_headroom_bytes']} bytes: {memory}")
        clock = [row["seconds"] for row in applied[1:]]
        return {"status": "PASS", "config": asdict(job.arm), "microbatch": job.batch,
                "finite_applied_updates": len(applied), "memory": memory, "median_update_seconds": statistics.median(clock),
                "median_input_tokens_per_second": statistics.median(row["input_tokens_per_second"] for row in applied[1:]),
                "median_sft_targets_per_second": statistics.median(row["supervised_targets_per_second"]
                                                                  for row in applied[1:]),
                "recovery": latest, "exports": exports}

    def check_monitor(self, job, metrics):
        baseline_path = job.directory / "monitor-base.json"
        if not baseline_path.is_file():
            return
        baseline = read(baseline_path)
        for event in (row for row in metrics if row["event"] == "monitor"):
            attempt = event["attempt"]
            path = job.directory / f"monitor-{attempt:08d}.json"
            if path.is_file() and attempt not in job.score_history:
                job.score_history[attempt] = policy.summarize(read(path), baseline, self.monitor)
                s = job.score_history[attempt]
                self.note("Scored adaptive monitor", arm=job.arm.name, attempt=attempt, strict=s["strict"],
                          relaxed=s["relaxed"], cases=s["cases"], proxy_deltas=s["proxy_deltas"])
        if job.score_history:
            self.keep_candidates(job, metrics)
        trigger = policy.early_stop(list(job.score_history.values()))
        if trigger:
            self.stop(job, trigger)

    def keep_candidates(self, job, metrics):
        prior_hashes = {row["sha256"] for row in self.snapshots}
        by_update = {event["updates"]: event["attempt"] for event in metrics if event["event"] == "update"
                     and event["applied"]}
        for sidecar in sorted(job.directory.glob("*.json")):
            if not (sidecar.stem in ("final", "best-monitor") or sidecar.name.startswith("candidate-")):
                continue
            path = sidecar.with_suffix(".pt")
            if not path.is_file():
                continue
            meta = read(sidecar)
            attempt = by_update.get(meta["updates"])
            if attempt not in job.score_history or meta["sha256"] in prior_hashes:
                continue
            key = f"{job.directory.name}-{attempt:08d}"
            if key in self.candidate_errors:
                continue
            candidate = {"key": key, "arm": asdict(job.arm), "attempt": attempt, "updates": meta["updates"],
                         "sha256": meta["sha256"], "score": job.score_history[attempt]}
            leads = sorted([*self.snapshots, candidate], key=policy.rank, reverse=True)[:2]
            frontier = policy.pareto([*self.snapshots, candidate])
            keeper = min(frontier, key=lambda item: (item["score"]["max_proxy_delta"], -item["score"]["strict"]))
            promotion = leads + ([keeper] if keeper not in leads else [])
            if candidate not in promotion:
                continue
            try:
                payload = deployment.verified_checkpoint(path, meta["sha256"], torch)
                expected = self.native_reference
                state = payload["model"]
                if (payload["base_sha256"] != CHECKPOINT_SHA256 or payload["model_config"] != expected["model_config"]
                        or payload["step"] != meta["updates"] or state.keys() != expected["model"].keys()
                        or any(t.dtype != torch.float32 or t.shape != expected["model"][n].shape
                               or not torch.isfinite(t).all().item() for n, t in state.items())):
                    raise ValueError("Candidate does not match finite native export contract")
                new = self.models / (key + ".pt")
                bounded_copy(path, new, meta["sha256"])
            except (OSError, ValueError, RuntimeError) as exc:
                self.note("Rejected candidate checkpoint", candidate=key, detail=str(exc))
                if job.process.poll() is not None:
                    self.candidate_errors.add(key)
                    self.errors.append(f"Rejected candidate {key}")
                continue
            candidate.update({"weights": str(new.relative_to(self.out)), "local_path": str(new),
                              "identity": payload["posttrain_identity"], "progress": payload["posttrain_progress"]})
            checkpoint.atomic_json(new.with_suffix(".json"), {k: v for k, v in candidate.items() if k != "local_path"})
            for old in self.snapshots:
                if old not in promotion and old["key"] != job.arm.parent and all(
                        item.arm.parent != old["key"] for item in self.active.values()):
                    file = Path(old["local_path"])
                    file.unlink(missing_ok=True)
                    file.with_suffix(".json").unlink(missing_ok=True)
            self.snapshots = promotion + [old for old in self.snapshots if old not in promotion and
                                           any(item.arm.parent == old["key"] for item in self.active.values())]
            prior_hashes.add(meta["sha256"])
            self.note("Preserved candidate", candidate=key, config=job.arm.name, sha256=meta["sha256"],
                      strict=candidate["score"]["strict"], proxy=candidate["score"]["max_proxy_delta"])

    def backup_and_prune(self, job):
        recovery = job.directory / "latest.json"
        best = self.snapshots[0] if self.snapshots else None
        if best and recovery.is_file() and best["arm"]["name"] == job.arm.name:
            latest = recovery_pointer(job.directory)
            backup = self.out / "recovery"
            backup.mkdir(exist_ok=True)
            target = backup / job.directory.name
            target.mkdir(exist_ok=True)
            bounded_copy(job.directory / latest["file"], target / latest["file"], latest["sha256"])
            checkpoint.atomic_json(target / "latest.json", latest)
            shutil.copyfile(job.cfg_path, target / "config.json")
            for name in ("metrics.jsonl", "monitor-base.json"):
                shutil.copyfile(job.directory / name, target / name)
            self.backup_rank = {"directory": str(target.relative_to(self.out)), "arm": asdict(job.arm),
                                "checkpoint": latest, "native_candidate": best["key"],
                                "parent": asdict(job.arm)["parent"],
                                "matching_boundary": best["attempt"] == int(Path(latest["file"]).stem.split("-")[-1])}
            for old in backup.iterdir():
                if old != target and old.is_dir():
                    for member in list(old.iterdir()):
                        if member.is_file():
                            member.unlink()
                    old.rmdir()
            for old in target.glob("resume-*.pt"):
                if old.name != latest["file"]:
                    old.unlink()
        for path in job.directory.glob("*.pt"):
            path.unlink()
        # Keep native receipt metadata and logs. pointers whose raw payload was pruned are explicitly marked.
        if recovery.is_file():
            checkpoint.atomic_json(job.directory / "retention.json", {"raw_slots_pruned": True,
                                   "retained_recovery": self.backup_rank if self.backup_rank and
                                   self.backup_rank["arm"]["name"] == job.arm.name else None})

    def finish(self, job, code, metrics):
        statuses = [row for row in metrics if row["event"] == "update"]
        log_tail = job.log_path.read_bytes()[-120_000:].decode("utf-8", errors="replace")
        reason = None if code == 0 else classify_failure(log_tail)
        if job.preflight and code == 0:
            try:
                proof = self.preflight_result(job, metrics)
            except MemoryError as exc:
                self.note("Preflight headroom gate failed", device=job.gpu, detail=str(exc))
                reason = "oom"
            except (KeyError, ValueError, RuntimeError, OSError) as exc:
                self.note("Preflight verification failed", device=job.gpu, detail=str(exc))
                reason = "integrity"
            else:
                self.preflight[job.gpu] = proof
                self.batch[job.gpu] = job.batch
                self.profile[job.gpu] = proof["median_update_seconds"]
        record = {"arm": asdict(job.arm), "device": job.gpu, "exit_code": code,
                  "status": "FAILED" if reason else "STOPPED" if job.stopping else "COMPLETED",
                  "reason": reason or job.stopping, "directory": str(job.directory.relative_to(self.out)),
                  "applied_updates": sum(row["applied"] for row in statuses),
                  "elapsed_seconds": round(time.monotonic() - job.start, 3),
                  "last_metrics": statuses[-1] if statuses else None}
        if statuses:
            applied = [row for row in statuses if row["applied"]]
            if applied:
                record["median_stable_seconds"] = statistics.median(row["seconds"] for row in (applied[1:] or applied))
                record["median_input_tokens_per_second"] = statistics.median(
                    row["input_tokens_per_second"] for row in (applied[1:] or applied))
                record["median_supervised_targets_per_second"] = statistics.median(
                    row["supervised_targets_per_second"] for row in (applied[1:] or applied))
        self.finished.append(record)
        self.note("Arm exited", **record)
        return reason

    def poll(self, queue, *, preflight=False):
        for gpu, job in list(self.active.items()):
            code = job.process.poll()
            metrics = journal_rows(job.directory / "metrics.jsonl")
            if preflight and code is None:
                job.samples.append({**self.memory(gpu), "arm_running": True})
            if not preflight:
                self.check_monitor(job, metrics)
            if code is None:
                if self.interrupted or self.time_left() < 110 or self.storage_available() < 650_000_000:
                    self.stop(job, "external interruption" if self.interrupted else
                              "time ceiling" if self.time_left() < 110 else "storage pressure")
                if job.stopping and time.monotonic() - job.stop_time > 100:
                    job.process.kill()
                continue
            del self.active[gpu]
            reason = self.finish(job, code, metrics)
            latest = job.directory / "latest.json"
            if preflight and reason == "oom" and job.batch > 2 and self.time_left() > 600:
                old_batch = job.batch
                for path in job.directory.glob("*.pt"):
                    path.unlink()
                self.launch(job.arm, gpu, preflight=True, batch=old_batch//2,
                            label=f"{job.arm.name}-m{old_batch//2}")
                continue
            if preflight:
                for path in job.directory.glob("*.pt"):
                    path.unlink()
                if reason:
                    self.errors.append(f"Required GPU preflight on cuda:{gpu}: {reason}")
                continue
            if reason == "device_lost":
                self.devices.remove(gpu)
            if (reason == "exited" and not job.recovered and latest.is_file() and self.time_left() > 420
                    and self.storage_available() >= SLOT_SPACE):
                try:
                    self.launch(job.arm, gpu, resume=job.directory, batch=job.batch, label=job.directory.name)
                    continue
                except (ValueError, RuntimeError, OSError) as exc:
                    self.note("Rejected exact recovery", arm=job.arm.name, detail=str(exc))
            try:
                self.backup_and_prune(job)
            except (ValueError, OSError, KeyError) as exc:
                self.note("Rejected recovery during archival", arm=job.arm.name, detail=str(exc))
                self.errors.append(f"{job.arm.name}: invalid recovery")
            if reason == "oom" and job.batch > 2 and not job.arm.name.endswith("-smaller") and self.time_left() > 420:
                # A layout change needs a fresh optimizer. Preserve data and effective examples.
                queue.insert(0, replace(job.arm, name=job.arm.name+"-smaller", microbatch=job.batch//2))
            elif reason:
                self.errors.append(f"{job.arm.name}: {reason}")

    def run_preflight(self):
        for gpu in self.devices:
            probe = self.out / f"sdpa-cuda-{gpu}.json"
            with (self.out / f"sdpa-cuda-{gpu}.log").open("w", encoding="utf-8") as stream:
                result = subprocess.run([sys.executable, "-B", "-m", "lifelm_posttrain_v1.gpu_probe",
                                         "--device", f"cuda:{gpu}", "--positions", "234", "--batch-size", "4",
                                         "--out", str(probe)], cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT,
                                        timeout=200)
            if result.returncode:
                raise RuntimeError(f"Required attention dispatch probe failed on cuda:{gpu}")
        for gpu, mode in enumerate(("full", "lora")):
            arm = policy.Arm(f"preflight-{mode}", mode=mode, replay_ce=.12, replay_kl=.60,
                             limit=250, epochs=2, stage="preflight")
            self.launch(arm, gpu, preflight=True)
        while self.active:
            self.poll([], preflight=True)
            if self.active:
                time.sleep(2)
        passed = set(self.preflight) == set(self.devices) and len(self.devices) == 2
        checkpoint.atomic_json(self.out / "preflight_status.json", {"status": "PASS" if passed else "FAIL",
                                                                   "arms": self.preflight, "errors": self.errors})
        self.note("PREFLIGHT PASS" if passed else "PREFLIGHT FAIL")
        if not passed:
            raise RuntimeError("Both required real-Base FP16 preflights must pass")

    def prior_resume(self, gpu):
        if not self.prior_recovery or self.prior is None:
            raise ValueError("No previous committed recovery slot was supplied")
        source = (self.prior / self.prior_recovery["directory"]).resolve()
        if not source.is_relative_to(self.prior) or not source.is_dir():
            raise ValueError("Invalid prior session recovery directory")
        original = policy.Arm(**self.prior_recovery["arm"])
        label = original.name + "-resume"
        target = self.runs / label
        target.mkdir()
        receipt = recovery_pointer(source)
        if receipt != self.prior_recovery["checkpoint"]:
            raise ValueError("Recovery pointer differs from previous committed receipt")
        state = torch.load(source / receipt["file"], map_location="cpu", weights_only=True, mmap=True)
        expected = read(source / "config.json")
        if state["identity"]["manifest_sha256"] != self.args.manifest_sha256:
            raise ValueError("Exact continuation needs the same verified training data")
        full_config = state["identity"]["config"]
        if any(full_config[key] != value for key, value in expected.items()):
            raise ValueError("Recovery configuration differs from saved training state")
        if full_config["update_budget"] == state["progress"]["attempts"]:
            self.note("Exact resume boundary already completed its schedule", arm=original.name)
            return
        bounded_copy(source / receipt["file"], target / receipt["file"], receipt["sha256"])
        for name in ("latest.json", "metrics.jsonl", "monitor-base.json"):
            shutil.copyfile(source / name, target / name)
        shutil.copyfile(source / "config.json", self.runs / f"{label}.config.json")
        self.attempted.add(original.name)
        self.launch(original, gpu, resume=target, label=label, batch=full_config["microbatch"])

    def campaign_queue(self):
        if self.args.plan:
            spec = read(self.args.plan)
            if spec.get("resume"):
                self.prior_resume(self.devices[0])
            return [policy.Arm(**row) for row in spec["arms"]]
        return policy.screen_arms()

    def finish_evaluation(self):
        if self.snapshots and self.devices and not self.interrupted and not self.active and self.time_left() > -300:
            command = [sys.executable, "-B", "-m", "lifelm_campaign_v1.confirm",
                       "--manifest", str(self.args.manifest), "--manifest-sha256", self.args.manifest_sha256,
                       "--tokenizer", str(self.args.tokenizer), "--base", str(self.args.base),
                       "--device", f"cuda:{self.devices[0]}", "--out", str(self.out / "confirmation.json")]
            for item in self.snapshots[:2]:
                command.extend(("--candidate", item["key"], item["local_path"], item["sha256"]))
            with (self.out / "confirmation.log").open("w") as log:
                result = subprocess.run(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, timeout=300)
            self.note("Reserved authored confirmation", exit_code=result.returncode)
            if result.returncode:
                self.errors.append("Reserved authored confirmation failed")
        if self.devices and self.time_left() > 650 and not self.interrupted:
            gpu = self.devices[-1]
            for length in (4096, 8192):
                if self.time_left() < 290:
                    break
                command = [sys.executable, "-B", "-m", "lifelm_campaign_v1.context_probe",
                           "--base", str(self.args.base), "--device", f"cuda:{gpu}", "--length", str(length),
                           "--out", str(self.out / f"context-{length}.json")]
                with (self.out / f"context-{length}.log").open("w") as log:
                    try:
                        result = subprocess.run(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, timeout=240)
                    except subprocess.TimeoutExpired:
                        self.note("Context capacity probe hit its time cap", positions=length)
                        break
                self.note("Separate context capacity probe", positions=length, exit_code=result.returncode)
                if result.returncode or not read(self.out / f"context-{length}.json")["headroom_pass"]:
                    break

    def train(self):
        queue = self.campaign_queue()
        while self.devices and (queue or self.active or self.time_left() > 420) and not self.interrupted:
            self.poll(queue)
            for gpu in self.devices:
                if gpu in self.active or not queue or self.time_left() < 420:
                    continue
                if self.storage_available() < ARM_SPACE * (1 + len(self.active)):
                    if not self.active:
                        self.note("Storage gate prevented launching another arm")
                        return
                    continue
                arm = queue.pop(0)
                measured = max(.05, self.profile[gpu])
                limit = min(arm.limit or 3200, max(32, math.floor((self.time_left() - 180) / (measured * 1.5))))
                total_rows = self.manifest["files"][arm.dataset]["rows"]
                limit = min(limit, math.ceil(total_rows/32)*arm.epochs)
                self.attempted.add(arm.name)
                self.launch(replace(arm, limit=limit), gpu)
            if not self.active and not queue:
                max_steps = max(80, int((self.time_left() - 230) / (max(self.profile.values()) * 1.6)))
                queue = policy.followups(self.snapshots, self.attempted, max_steps)
                if queue:
                    self.note("Selected conditional follow-up portfolio", arms=[asdict(arm) for arm in queue])
                else:
                    self.note("No additional experiment met the independent promotion criteria")
                    return
            if self.time_left() < 420 and not self.active:
                return
            time.sleep(4)

    def finalize(self, status):
        candidates = [{k: v for k, v in candidate.items() if k != "local_path"} for candidate in self.snapshots]
        usage = {}
        telemetry = self.out / "gpu_telemetry.csv"
        if telemetry.exists():
            with telemetry.open() as stream:
                for row in csv.reader(stream):
                    if len(row) >= 6 and row[1].strip().isdigit() and re.fullmatch(r"\s*\d+(?:\s*%)?\s*", row[3]):
                        usage.setdefault(row[1].strip(), []).append(int(row[3].strip().rstrip("%").strip()))
        utilization = {gpu: {"median_pct": statistics.median(values), "peak_pct": max(values), "sample_count": len(values)}
                       for gpu, values in usage.items()}
        confirmation = self.out / "confirmation.json"
        capacity = {length: read(self.out / f"context-{length}.json") for length in (4096, 8192)
                    if (self.out / f"context-{length}.json").exists()}
        report = {"status": status, "elapsed_wall_seconds": time.monotonic() - self.started,
                  "budget_seconds": self.budget, "gross_envelope_seconds": self.gross_budget,
                  "quota_assumed_charge_factor": self.args.charge_factor, "gpu_preflight": self.preflight,
                  "arms": self.finished, "candidates": candidates, "recovery": self.backup_rank,
                  "gpu_utilization": utilization, "reserved_author_confirmation": confirmation.name if confirmation.exists() else None,
                  "long_context_capacity": capacity,
                  "errors": self.errors, "frozen_gate": "PENDING_LOCAL_EVALUATION",
                  "retention_measurement": "authored anchor proxy only"}
        checkpoint.atomic_json(self.out / "session_report.json", report)
        lines = [f"# LifeLM autonomous campaign · {status}", "",
                 f"Elapsed notebook campaign time {report['elapsed_wall_seconds']/3600:.3f} hours.", "",
                 f"Required GPU preflight {'PASS' if len(self.preflight) == 2 else 'FAIL'}.",
                 "Frozen retention and semantic behavior gates require local evaluation.", "",
                 "## Experimental arms", "",
                 "| Arm | Status | Applied updates | Runtime s | Decision |", "|---|---|---:|---:|---|"]
        for row in self.finished:
            lines.append(f"| {row['arm']['name']} | {row['status']} | {row['applied_updates']} | "
                         f"{row['elapsed_seconds']:.1f} | {row['reason'] or 'planned boundary'} |")
        lines.extend(["", "## Retained provisional candidates", ""])
        for row in candidates:
            score = row["score"]
            lines.append(f"- {row['key']} produced {score['strict']}/{score['cases']} strict completions in "
                         f"{score['families']} families with peak anchor-domain Δ {score['max_proxy_delta']:+.4f}. "
                         f"Weights {row['weights']} · SHA-256 `{row['sha256']}`.")
        if not candidates:
            lines.append("No native candidate survived verification and retention policy.")
        lines.extend(["", "## Retrieval", "",
                      "- Read `session_report.json` and `decisions.jsonl`. Each candidate sidecar contains actual generations.",
                      "- Carry the `candidates/` and `recovery/` directories as private committed output. "
                      "Recovery and native exports have distinct identities."])
        if self.errors:
            lines.extend(["", "## Diagnostic failures", ""] + [f"- {error}" for error in self.errors])
        checkpoint.atomic_write(self.out / "SESSION_REPORT.md",
                                lambda stream: stream.write(("\n".join(lines) + "\n").encode()))
        self.note(f"CAMPAIGN {status}", evidence="session_report.json")

    def run(self):
        status = "FAILURE"
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: setattr(self, "interrupted", True))
        telemetry = None
        try:
            self.prepare()
            with (self.out / "gpu_telemetry.csv").open("w") as log:
                telemetry = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total",
                                              "--format=csv", "-l", "5"], stdout=log, stderr=subprocess.STDOUT)
            self.run_preflight()
            self.train()
            self.finish_evaluation()
            status = ("SUCCESS" if self.snapshots and not self.errors and not self.interrupted
                      else "PARTIAL" if self.snapshots else "FAILURE")
        except Exception as exc:
            self.errors.append(str(exc))
            self.note("Campaign stopped on a validation or runtime failure", error=repr(exc))
            if self.snapshots and len(self.preflight) == 2:
                status = "PARTIAL"
        finally:
            for job in self.active.values():
                self.stop(job, "campaign finalization")
            for job in self.active.values():
                try:
                    job.process.wait(timeout=100)
                except subprocess.TimeoutExpired:
                    job.process.kill()
                    job.process.wait()
            if telemetry:
                telemetry.terminate()
                try:
                    telemetry.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    telemetry.kill()
                    telemetry.wait()
            if not (self.out / "preflight_status.json").exists():
                checkpoint.atomic_json(self.out / "preflight_status.json", {"status": "FAIL", "arms": self.preflight,
                                                                           "errors": self.errors})
            self.finalize(status)
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "base", "tokenizer", "out"):
        parser.add_argument("--"+name, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--hours", type=float, default=11.)
    parser.add_argument("--quota-hours", type=float, default=26.5)
    parser.add_argument("--charge-factor", type=int, default=2)
    parser.add_argument("--spent-seconds", type=float, default=0.)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    result = Campaign(args).run()
    return 1 if result == "FAILURE" else 0


if __name__ == "__main__":
    raise SystemExit(main())
