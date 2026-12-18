"""Run transactional, short-context post-training experiments on one device."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
import json
import math
from pathlib import Path
import platform
import random
import signal
import sys
import time

import torch
from torch.nn import functional as F

from lifelm_v02_week_3.inference.engine import generate_text
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, file_sha256
from . import checkpoint
from .data import (DOMAINS, DIGEST_PATTERN, epoch_batches, fingerprint, instruction_batch, load_instructions,
                   load_manifest, load_replay, load_tokenizer, replay_batch, replay_samples)
from .objectives import TrainingModel, configure_updates, instruction_loss, replay_loss


@dataclass(frozen=True)
class Config:
    dataset: str = "mixed4k.jsonl"
    seed: int = 9513
    mode: str = "full"
    rank: int = 16
    alpha: float = 32
    lr: float = 1e-5
    weight_decay: float = .01
    warmup: float = .08
    epochs: int = 2
    update_examples: int = 32
    microbatch: int = 8
    micro_tokens: int = 2048
    length_bucket: int = 256
    eos_weight: float = 1.0
    length_power: float = 0.0
    replay_ce: float = 0.0
    replay_kl: float = 0.0
    replay_per_domain: int = 1
    precision: str = "fp16"
    grad_clip: float = 1.0
    save_every: int = 100
    evaluate_every: int = 125
    monitor_per_family: int = 2
    replay_monitor_windows: int = 4
    max_consecutive_skips: int = 8
    update_budget: int | None = None

    def check(self, device):
        positive = (self.epochs, self.update_examples, self.microbatch, self.micro_tokens, self.length_bucket,
                    self.replay_per_domain, self.save_every, self.evaluate_every, self.monitor_per_family,
                    self.replay_monitor_windows, self.max_consecutive_skips, self.rank)
        floats = (self.alpha, self.lr, self.warmup, self.grad_clip, self.weight_decay, self.eos_weight,
                  self.length_power, self.replay_ce, self.replay_kl)
        if (any(type(x) is not int or x < 1 for x in positive) or not all(math.isfinite(x) for x in floats)
                or self.lr <= 0 or self.grad_clip <= 0 or self.alpha <= 0
                or min(self.eos_weight, self.replay_ce, self.replay_kl, self.weight_decay) < 0
                or not 0 <= self.warmup < 1 or not 0 <= self.length_power <= 1
                or self.precision not in ("fp32", "fp16") or self.mode not in ("full", "lora")
                or self.length_bucket % self.update_examples
                or (self.update_budget is not None and (type(self.update_budget) is not int or self.update_budget < 1))):
            raise ValueError("Invalid training configuration")
        if device.type != "cuda" and self.precision != "fp32":
            raise ValueError("Select FP32 for CPU preflight")


class Journal:
    def __init__(self, path, resume_attempts=None):
        self.path = path
        if resume_attempts is not None and path.exists():
            kept = []
            for line in path.read_bytes().splitlines(keepends=True):
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    break
                if row["attempt"] <= resume_attempts:
                    kept.append(line if line.endswith(b"\n") else line + b"\n")
            checkpoint.atomic_write(path, lambda stream: stream.writelines(kept))

    def append(self, attempt, event, **values):
        row = {"attempt": attempt, "event": event, **values}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
        if event != "update" or attempt <= 4 or attempt % 20 == 0:
            print(json.dumps(row, allow_nan=False), flush=True)


def apply_update(model, teacher, batches, replay, optimizer, scaler, device, config):
    optimizer.zero_grad(set_to_none=True)
    denominator = sum((ex.answer_length + config.eos_weight) * ex.answer_length ** (-config.length_power)
                      for batch in batches for ex in batch)
    sums = torch.zeros(5, device=device)
    answer_count = sum(ex.answer_length for batch in batches for ex in batch)
    eos_count = sum(len(batch) for batch in batches)
    replay_count = sum(len(window) - 1 for window in replay)
    amp = config.precision == "fp16"
    for batch in batches:
        inputs, positions, targets, weights = instruction_batch(batch, device, config.eos_weight, config.length_power)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model.supervised_logits(inputs, positions)
        objective, answer_nll, eos_nll = instruction_loss(logits, targets, weights)
        sums[:3] += torch.stack((objective.detach(), answer_nll, eos_nll))
        scaler.scale(objective / denominator).backward()
    for start in range(0, len(replay), config.microbatch):
        inputs, targets = replay_batch(replay[start:start + config.microbatch], device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(inputs, use_precomputed_rope=True).reshape(-1, model.config["vocab_size"])
            teacher_logits = None
            if teacher is not None:
                with torch.no_grad():
                    teacher_logits = teacher(inputs, use_precomputed_rope=True).reshape_as(logits)
        ce, kl = replay_loss(logits, targets, teacher_logits)
        objective = config.replay_ce * ce
        sums[3] += ce.detach()
        if kl is not None:
            sums[4] += kl.detach()
            objective = objective + config.replay_kl * kl
        scaler.scale(objective / replay_count).backward()
    if not torch.isfinite(sums).all().item():
        raise FloatingPointError("Non-finite loss")
    scaler.unscale_(optimizer)
    params = [p for p in model.parameters() if p.grad is not None]
    norm = torch.nn.utils.get_total_norm([p.grad for p in params])
    finite_norm = torch.isfinite(norm).item()
    if finite_norm:
        torch.nn.utils.clip_grads_with_norm_(params, config.grad_clip, norm)
    elif not scaler.is_enabled() or all(torch.isfinite(p.grad).all().item() for p in params):
        raise FloatingPointError("Non-finite gradient norm without recoverable AMP overflow")
    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    scale_after = scaler.get_scale()
    weighted, answer_nll, eos_nll, replay_ce, replay_kl = sums.tolist()
    return {"applied": scale_after >= scale_before, "scale": scale_after,
            "grad_norm": float(norm) if finite_norm else None, "instruction_loss": weighted / denominator,
            "answer_nll": answer_nll / answer_count, "eos_nll": eos_nll / eos_count,
            "answer_targets": answer_count, "eos_targets": eos_count, "replay_targets": replay_count,
            "replay_nll": replay_ce / replay_count if replay_count else None,
            "replay_kl": replay_kl / replay_count if teacher is not None else None}


@torch.inference_mode()
def monitor(model, tokenizer, examples, replay_windows, device, config):
    model.eval()
    result = {}
    losses = torch.zeros(2, device=device)
    count = eos = 0
    batch_size = min(4, config.microbatch)
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        inputs, positions, targets, weights = instruction_batch(batch, device, 1., 0.)
        _, answer_nll, eos_nll = instruction_loss(model.supervised_logits(inputs, positions), targets, weights)
        losses += torch.stack((answer_nll, eos_nll))
        count += sum(ex.answer_length for ex in batch)
        eos += len(batch)
    answer_loss, eos_loss = losses.tolist()
    result["answer_nll"] = answer_loss / count
    result["eos_nll"] = eos_loss / eos
    result["sft_nll"] = (answer_loss + eos_loss) / (count + eos)
    replay = {}
    for domain, windows in replay_windows.items():
        total, targets_seen = 0.0, 0
        windows = windows[:config.replay_monitor_windows]
        for start in range(0, len(windows), batch_size):
            inputs, targets = replay_batch(windows[start:start + batch_size], device)
            logits = model(inputs, use_precomputed_rope=True).reshape(-1, model.config["vocab_size"])
            total += float(F.cross_entropy(logits, targets, reduction="sum"))
            targets_seen += targets.numel()
        replay[domain] = total / targets_seen
    result["replay_monitor_nll"] = replay
    small = defaultdict(list)
    for example in examples:
        family = example.row["family_id"]
        if len(small[family]) < config.monitor_per_family:
            small[family].append(example)
    outputs = []
    for family in sorted(small):
        for example in small[family]:
            prefix = example.inputs[:-example.answer_length]
            text, ids, stop = generate_text(model, list(prefix), tokenizer, eos_id=0, device=str(device),
                                           use_optimized=True, context_length=2048, max_new_tokens=36,
                                           temperature=0.0, top_p=1.0, seed=config.seed, role_stopping=False,
                                           initial_eos_suppression=False, short_cycle_detection=False,
                                           stop_sequences=[])
            expected = example.row["answer"]
            clean = text.strip()
            # Explicit-format, project-authored monitoring references.
            correct = clean == expected and stop == "eos"
            if family == "ptv1-monitor-missing":
                correct = clean.lower() == expected and stop == "eos"
            outputs.append({"id": example.row["id"], "family": family, "category": example.row["category"],
                            "answerability": example.row.get("answerability"), "response": text,
                            "expected": expected, "stop": stop, "tokens": len(ids), "correct": correct,
                            "short_miss_eos": not correct and len(ids) <= 4 and stop == "eos"})
    result["generated"] = outputs
    result["correct"] = sum(row["correct"] for row in outputs)
    result["generated_count"] = len(outputs)
    result["short_miss_eos"] = sum(row["short_miss_eos"] for row in outputs)
    result["domain_correct"] = {domain: [sum(row["correct"] for row in outputs if row["category"] == domain),
                                        sum(row["category"] == domain for row in outputs)]
                                for domain in sorted({row["category"] for row in outputs})}
    model.train()
    return result


def setup_optimizer(model, config, planned, device):
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    other = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": config.weight_decay},
                                  {"params": other, "weight_decay": 0.}], lr=config.lr,
                                 betas=(.9, .95), fused=device.type == "cuda")
    warmup = max(1, round(planned * config.warmup))

    def schedule(completed):
        if completed < warmup:
            return (completed + 1) / warmup
        return max(.1, 1 - .9 * (completed - warmup) / max(1, planned - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16", init_scale=1024)
    return optimizer, scheduler, scaler


def plan(examples, config):
    by_epoch = [epoch_batches(examples, config.seed, epoch, config.microbatch,
                              config.update_examples, config.length_bucket, config.micro_tokens)
                for epoch in range(config.epochs)]
    updates = [update for epoch in by_epoch for update in epoch]
    if config.update_budget is not None:
        if config.update_budget > len(updates):
            raise ValueError("The requested attempt budget exceeds configured example exposures")
        updates = updates[:config.update_budget]
    return updates


def plan_metrics(updates, config, replay_width):
    groups = [batch for update in updates for batch in update]
    examples = [ex for batch in groups for ex in batch]
    genuine = sum(len(ex.inputs) for ex in examples)
    padded = sum(len(batch) * max(len(ex.inputs) for ex in batch) for batch in groups)
    return {"attempts": len(updates), "microbatches": len(groups), "example_exposures": len(examples),
            "genuine_sft_input_positions": genuine, "padded_sft_input_positions": padded,
            "padding_positions": padded - genuine, "supervised_targets": sum(len(ex.targets) for ex in examples),
            "replay_targets": len(updates) * replay_width * len(DOMAINS) * config.replay_per_domain,
            "max_padded_microbatch_positions": max(len(batch) * max(len(ex.inputs) for ex in batch)
                                                   for batch in groups)}


def load_model(weights, config, device):
    model = TrainingModel(checkpoint.MODEL_CONFIG)
    model.load_state_dict(weights, strict=True)
    if sum(p.numel() for p in model.parameters()) != 99_631_744:
        raise ValueError("Unexpected native model parameter count")
    configure_updates(model, config.mode, config.rank, config.alpha)
    return model.to(device)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def identity(args, config, size, device):
    code = Path(__file__).parent
    paths = [code / name for name in ("trainer.py", "objectives.py", "data.py", "checkpoint.py")]
    project = code.parent / "lifelm_v02_week_3"
    paths += [project / "transformer.py", project / "train_sft.py"] + sorted((project / "inference").glob("*.py"))
    hardware = {"type": device.type, "torch": str(torch.__version__), "cuda": torch.version.cuda,
                "python": platform.python_version(), "threads": torch.get_num_threads()}
    if device.type == "cuda":
        hardware["name"] = torch.cuda.get_device_name(device)
        hardware["capability"] = list(torch.cuda.get_device_capability(device))
        hardware["deterministic"] = torch.are_deterministic_algorithms_enabled()
    return {"config": asdict(config), "configuration_sha256": fingerprint(asdict(config)),
            "training_code_sha256": {str(path.relative_to(code.parent)): file_sha256(path) for path in paths},
            "manifest_sha256": args.manifest_sha256, "base_sha256": CHECKPOINT_SHA256,
            "start_sha256": args.start_sha256, "train_size": size, "hardware": hardware}


@contextmanager
def run_lock(directory, resume):
    if not resume:
        directory.mkdir(parents=True, exist_ok=False)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def record_monitor(directory, result, base_result, progress, journal, seconds):
    attempt = progress["attempts"]
    delta = {domain: loss - base_result["replay_monitor_nll"][domain]
             for domain, loss in result["replay_monitor_nll"].items()}
    result["replay_monitor_delta"] = delta
    checkpoint.atomic_json(directory / f"monitor-{attempt:08d}.json", result)
    journal.append(attempt, "monitor", seconds=seconds, reward_exact=result["correct"],
                   generated=result["generated_count"], short_miss_eos=result["short_miss_eos"],
                   replay_delta=delta, nll=result["sft_nll"])
    # This disjoint train-stream signal screens candidates. The frozen gate decides deployment.
    key = [int(max(delta.values()) <= .05), result["correct"], -max(delta.values()), -attempt]
    better = progress["monitor_best_key"] is None or key > progress["monitor_best_key"]
    if better:
        progress["monitor_best_key"] = key
        progress["monitor_best_attempt"] = attempt
    return better


def train(args, config, examples, updates, monitor_data, replay_train, replay_monitor, tokenizer, device, metrics):
    signal_reason = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, _frame: signal_reason.append(signal.Signals(signum).name))
    with run_lock(args.out, args.resume):
        torch.manual_seed(config.seed)
        random.seed(config.seed)
        receipt = identity(args, config, len(examples), device)
        start_weights = checkpoint.starting_weights(args.start, args.start_sha256, args.warm_start)
        model = load_model(start_weights, config, device)
        del start_weights
        optimizer, scheduler, scaler = setup_optimizer(model, config, len(updates), device)
        progress = {"attempts": 0, "updates": 0, "skips": 0, "consecutive_skips": 0,
                    "monitor_best_attempt": None, "monitor_best_key": None, "example_exposures": 0,
                    "sft_input_positions": 0, "supervised_targets": 0, "replay_targets": 0}
        teacher = None
        base_elapsed = time.monotonic()
        base_path = args.out / "monitor-base.json"
        if not args.resume or config.replay_kl:
            base_weights = checkpoint.starting_weights(args.base, CHECKPOINT_SHA256, False)
            base_config = Config(mode="full", precision=config.precision)
            teacher = load_model(base_weights, base_config, device).requires_grad_(False).eval()
            del base_weights
        if args.resume:
            progress = checkpoint.restore(args.out, model, optimizer, scheduler, scaler, receipt, device)
        journal = Journal(args.out / "metrics.jsonl", progress["attempts"] if args.resume else None)
        if args.resume and base_path.exists():
            base_result = json.loads(base_path.read_text())
        else:
            if teacher is None:
                raise ValueError("Recovery must include the saved monitoring Base receipt")
            base_result = monitor(teacher, tokenizer, monitor_data, replay_monitor, device, config)
            teacher.eval()
            checkpoint.atomic_json(base_path, base_result)
        if not config.replay_kl:
            del teacher
            teacher = None
        journal.append(progress["attempts"], "start", data_plan=metrics, resumed=args.resume,
                       trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       base_setup_seconds=time.monotonic() - base_elapsed, hardware=receipt["hardware"])
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        deadline = time.monotonic() + args.max_wall_seconds if args.max_wall_seconds is not None else math.inf
        applied_at_start = progress["updates"]
        for batches in updates[progress["attempts"]:]:
            if signal_reason or time.monotonic() >= deadline:
                break
            attempt = progress["attempts"] + 1
            replay = replay_samples(replay_train, config.seed, attempt, config.replay_per_domain) if replay_train else []
            started = time.monotonic()
            lr = optimizer.param_groups[0]["lr"]
            result = apply_update(model, teacher, batches, replay, optimizer, scaler, device, config)
            sync(device)
            seconds = time.monotonic() - started
            if result["applied"]:
                scheduler.step()
                progress["updates"] += 1
                progress["consecutive_skips"] = 0
            else:
                progress["skips"] += 1
                progress["consecutive_skips"] += 1
            progress["attempts"] = attempt
            genuine = sum(len(ex.inputs) for batch in batches for ex in batch)
            padded = sum(len(batch) * max(len(ex.inputs) for ex in batch) for batch in batches)
            progress["example_exposures"] += result["eos_targets"]
            progress["sft_input_positions"] += genuine
            progress["supervised_targets"] += result["answer_targets"] + result["eos_targets"]
            progress["replay_targets"] += result["replay_targets"]
            journal.append(attempt, "update", updates=progress["updates"], lr=lr, seconds=seconds,
                           genuine_sft_positions=genuine, padded_sft_positions=padded,
                           input_tokens_per_second=(genuine + result["replay_targets"]) / seconds,
                           supervised_targets_per_second=(result["answer_targets"] + result["eos_targets"]) / seconds,
                           peak_cuda_allocated=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                           peak_cuda_reserved=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
                           **result)
            done = attempt == len(updates)
            bounded = args.stop_after is not None and progress["updates"] - applied_at_start >= args.stop_after
            numeric_stop = progress["consecutive_skips"] >= config.max_consecutive_skips
            interrupted = bounded or bool(signal_reason) or time.monotonic() >= deadline or numeric_stop
            best = False
            if (attempt % config.evaluate_every == 0 or done or (interrupted and args.preflight)) and progress["updates"]:
                measure_start = time.monotonic()
                report = monitor(model, tokenizer, monitor_data, replay_monitor, device, config)
                sync(device)
                best = record_monitor(args.out, report, base_result, progress, journal, time.monotonic() - measure_start)
            if best or done or interrupted or attempt % config.save_every == 0:
                can_export = progress["updates"] > 0 and (best or done or attempt % config.save_every == 0 or args.preflight)
                save_start = time.monotonic()
                if can_export:
                    if best:
                        checkpoint.export(args.out, "best-monitor", model, progress, receipt)
                    if done:
                        checkpoint.export(args.out, "final", model, progress, receipt)
                    elif not args.preflight:
                        checkpoint.export(args.out, f"candidate-{attempt:08d}", model, progress, receipt)
                        for old in sorted(args.out.glob("candidate-????????.pt"))[:-2]:
                            old.unlink()
                            old.with_suffix(".json").unlink()
                    else:
                        checkpoint.export(args.out, "preflight", model, progress, receipt)
                saved = checkpoint.save_recovery(args.out, model, optimizer, scheduler, scaler, progress, receipt, device)
                journal.append(attempt, "checkpoint", seconds=time.monotonic() - save_start, **saved)
            if numeric_stop:
                raise FloatingPointError("Too many consecutive skipped optimizer updates")
            if interrupted:
                break
        journal.append(progress["attempts"], "end", **{k: v for k, v in progress.items() if k != "attempts"},
                       completed=progress["attempts"] == len(updates), signals=signal_reason)
        if args.preflight and progress["updates"] - applied_at_start < args.stop_after:
            raise RuntimeError("Preflight did not produce the requested applied updates")
        return progress


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("plan", "train", "preflight"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--start", type=Path)
    parser.add_argument("--start-sha256", default=CHECKPOINT_SHA256)
    parser.add_argument("--warm-start", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--max-wall-seconds", type=float)
    parser.add_argument("--threads", default=2, type=int)
    args = parser.parse_args(argv)
    args.preflight = args.operation == "preflight"
    if args.preflight and args.stop_after is None:
        args.stop_after = 3
    if args.threads < 1 or (args.stop_after is not None and args.stop_after < 1):
        parser.error("Thread count and stop counters must be positive")
    if args.max_wall_seconds is not None and (not math.isfinite(args.max_wall_seconds) or args.max_wall_seconds <= 0):
        parser.error("Wall-time limit must be positive and finite")
    if any(not DIGEST_PATTERN.fullmatch(x) for x in (args.manifest_sha256, args.start_sha256)):
        parser.error("Expected full lowercase SHA-256 digests")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    config = Config(**json.loads(args.config.read_text()))
    config.check(device)
    if args.operation != "plan":
        if args.out is None or args.base is None:
            parser.error("Training requires --out and --base")
        args.out = args.out.resolve()
        args.start = args.start or args.base
        if device.type == "cuda":
            torch.cuda.set_device(device)
    manifest = load_manifest(args.manifest, args.manifest_sha256)
    directory = args.manifest.parent
    tokenizer = load_tokenizer(args.tokenizer)
    examples = load_instructions(directory, manifest, config.dataset, tokenizer, "train")
    updates = plan(examples, config)
    replay_width = manifest["files"]["replay_train_math.bin"]["targets_per_window"] if config.replay_ce or config.replay_kl else 0
    metrics = plan_metrics(updates, config, replay_width)
    if args.operation == "plan":
        print(json.dumps(metrics, indent=2))
        return
    monitor_data = load_instructions(directory, manifest, "monitor.jsonl", tokenizer, "monitor")
    if {ex.row["family_id"] for ex in examples} & {ex.row["family_id"] for ex in monitor_data}:
        raise ValueError("Training and monitoring families must be disjoint")
    replay_train = load_replay(directory, manifest, "train") if replay_width else {}
    replay_monitor = load_replay(directory, manifest, "monitor")
    train(args, config, examples, updates, monitor_data, replay_train, replay_monitor, tokenizer, device, metrics)


if __name__ == "__main__":
    main()
