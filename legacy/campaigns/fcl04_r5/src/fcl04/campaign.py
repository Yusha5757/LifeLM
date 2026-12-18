"""Run the immutable capacity plan with durable retention-safe recovery."""
import argparse
from dataclasses import asdict
import fcntl
import os
from pathlib import Path
import random
import math
import sys
import time

import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn.parallel import DistributedDataParallel

from fcl03.checkpointing import (CheckpointManager, atomic_json, file_sha256, load_checkpoint,
                                 restore_training_state, starting_weights, weights_digest)
from fcl03.dist_utils import all_gather_object, broadcast_object, cleanup, init_distributed
from fcl03.engine import UpdateScheduler
from fcl03.modeling import build_model, split_weight_decay
from fcl03.objectives import CoordinatedOutOfMemory, backward_update, optimizer_step
from fcl03.visibility import CampaignConsole
from .data import CAPS, Data, _receipt, digest, local_steps, make_schedule, read_json, verify_contents
from .gates import choose_main, evaluate, health, promotion_status, retention, retention_gate
from .ledger import Ledger
from .r5_policy import boundary_decision, final_checks, json_safe, log_checks
from .r5_resume import (check_charged_prefix, commit_r4_resume, load_r4_weights, r4_pending,
                        resumed_clock)


def inspect(data, cfg):
    for key in ("sft_context", "cpt_context", "replay_context"):
        extra = int(key == "replay_context")
        if not 2 <= cfg[key] <= cfg["model"]["context_length"] - extra:
            raise ValueError(f"Invalid model context geometry: {key}")
    phases, receipts = make_schedule(data, cfg)
    plan = digest({name: [asdict(row) for row in rows] for name, rows in phases.items()})
    blockers = list(data.manifest["blockers"])
    if data.manifest["role"] != "production":
        blockers.append("Dataset role is " + data.manifest["role"])
    if cfg.get("sft_first"):
        stage = receipts["sft"]
        if cfg.get("startup_diagnostics") and len(phases["startup"]) != 4:
            blockers.append("Four authenticated diagnostic allocations are required")
        if len(phases["sft"]) < cfg["main_steps_min"]:
            blockers.append(f"SFT capacity {len(phases['sft'])} below minimum {cfg['main_steps_min']}")
        if len(phases["sft"]) <= cfg["safety_updates"]:
            blockers.append("SFT capacity does not extend beyond the initial safety checks")
        if set(stage["by_capability"]) != set(CAPS):
            blockers.append("At least one supervised capability has zero planned presentations")
        eos = stage["streams"].get("eos", 0)
        short = sum(int(data.sft.answer_tokens[i]) < 12 for batch in phases["sft"] for i in batch.examples)
        if eos and short / eos > cfg["short_answer_eos_max_share"]:
            blockers.append("Short-answer examples exceed the configured EOS-share ceiling")
        if cfg.get("controls_sha256") != data.manifest.get("controls_sha256"):
            blockers.append("Frozen evaluation controls are not pinned to this campaign")
        education = 0 if data.cpt is None else len(data.cpt.tokens)
        if education > 50_000:
            blockers.append(f"Educational token ceiling exceeded: {education}")
        blockers.extend(f"Replay clearance missing: {domain}" for domain, info in data.replay_info.items()
                        if info.get("clearance") != "verified_disjoint")
        return phases, {"plan_sha256": plan, "stages": receipts, "blockers": blockers,
                        "authorized_updates": 0 if blockers else len(phases["sft"]),
                        "short_answer_eos_share": short/eos if eos else None,
                        "educational_unique_tokens": education,
                        "startup_allocation": [asdict(batch) for batch in phases.get("startup", [])]}
    if phases["direct"] != phases["matched"]:
        raise ValueError("Matched SFT schedule differs by arm")
    for phase, minimum in (("direct", "pilot"), ("cpt", "cpt"), ("main", "main")):
        if len(phases[phase]) < cfg[minimum + "_steps_min"]:
            blockers.append(f"{phase}: {len(phases[phase])} updates versus minimum {cfg[minimum + '_steps_min']}")
    for name in ("direct", "matched", "main"):
        stage = receipts[name]
        short_extract = stage["eos_by_source"].get("squad2", 0)
        eos_count = stage["streams"].get("eos", 0)
        if eos_count and short_extract / eos_count > .45:
            blockers.append(f"{name}: SQuAD exceeds 45% of EOS targets")
    cpt = receipts["cpt"]
    replay = sum(cpt["replay"].values())
    prose = cpt["streams"].get("cpt_targets", 0)
    fraction = replay / (replay + prose) if replay + prose else 0
    if not .10 <= fraction <= .20:
        blockers.append(f"CPT replay target share {fraction:.4f} is outside 0.10–0.20")
    return phases, {"plan_sha256": plan, "stages": receipts, "cpt_replay_target_fraction": fraction,
                    "blockers": blockers}


def coordinated(rank, func):
    result = None
    if rank == 0:
        try:
            result = (True, func())
        except Exception as exc:
            result = (False, f"{type(exc).__name__}: {exc}")
    ok, value = broadcast_object(result)
    if not ok:
        raise RuntimeError(value)
    return value


def amp_dtype(device, policy):
    if device.type != "cuda":
        return False
    if policy == "bf16":
        major, _ = torch.cuda.get_device_capability(device)
        if major < 8 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Native BF16 is unavailable on this CUDA device")
        return torch.bfloat16
    if policy != "fp16":
        raise ValueError("Unsupported CUDA precision")
    return torch.float16


def restore(manager, receipt, device):
    path = manager.root / ("recovery_safe" if receipt["kind"] == "durable"
                           else "recovery_rolling") / receipt["file"]
    payload = load_checkpoint(path, manager.identity, verify_file=True)
    if payload["world_size"] != manager.world:
        raise ValueError("Checkpoint world size changed")
    data = restore_training_state(payload, manager.model, manager.optimizer, manager.scaler, device)
    return data["progress"]


def all_ranks(action):
    """Raise a rank-local failure on every worker before the next collective."""
    try:
        value, error = action(), None
    except Exception as exc:
        value, error = None, f"{type(exc).__name__}: {exc}"
    errors = all_gather_object(error)
    if any(errors):
        raise RuntimeError(f"Rank-local failure: {errors}")
    return value


def load_native(model, file, sha, cfg):
    state = starting_weights(file, sha, cfg["model"])
    module = model.module if hasattr(model, "module") else model
    module.load_state_dict(state, strict=True)


def run_phase(name, updates, origin, reference, base_ce, runtime):
    (cfg, data, model, tokenizer, controls, output, identity, ledger, rank, world, device,
     precision, console, train_deadline, deadline, fixture) = runtime
    stage_id = {**identity, "phase": name, "origin_sha": origin["sha256"]}
    checkpoint_root = output / name

    status, reopen = coordinated(rank, lambda: (ledger.get(f"result_{name}"),
        r4_pending(ledger, cfg, updates) if name == "sft" else None))
    if status is not None and reopen is None:
        return status
    seed = cfg["seed"] + {"direct": 1, "matched": 1, "cpt": 2, "main": 3, "sft": 1}[name] + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    all_ranks(lambda: load_native(model, Path(origin["path"]), origin["sha256"], cfg))
    optimizer = torch.optim.AdamW(split_weight_decay(model), lr=cfg["sft_peak_lr"],
                                  betas=(.9, .95), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == torch.float16, init_scale=1024)
    peak = cfg["cpt_peak_lr"] if name == "cpt" else cfg["sft_peak_lr"]
    scheduler = UpdateScheduler({"optimizer.peak_lr": peak, "optimizer.floor_lr": peak * .15,
                                 "optimizer.warmup_fraction": .05, "optimizer.warmup_cap_updates": 250},
                                len(updates))
    manager = CheckpointManager(checkpoint_root, model, optimizer, scheduler.state(0), scaler,
                                stage_id, rank, world, device, cfg["base_sha256"],
                                cfg["disk_cap_bytes"], budget_root=output if cfg.get("sft_first") else None)
    if reopen is not None:
        progress, weight_sha = all_ranks(lambda: load_r4_weights(
            model, output, stage_id, cfg["model"]))
        progress["behavior_streaks"] = reopen["streaks"]
        manager.scheduler_state = scheduler.state(progress["update"])
        receipt = manager.save("durable", "r5-resumed-boundary", progress=progress,
                               expected_weights_sha256=weight_sha)
        audit = coordinated(rank, lambda: commit_r4_resume(ledger, receipt, reopen))
        coordinated(rank, lambda: atomic_json(output / "r5_resume.json", audit))
        if rank == 0:
            log_checks(console, progress["attempt_cursor"], "Resume boundary", reopen["checks"], reopen["action"])
            console.line(f"Adopted stage weights with {progress['update']} updates. "
                         f"Next attempt {progress['attempt_cursor']+1}/{len(updates)}. "
                         "Fresh AdamW moments and AMP scaler. Prior exposure statuses preserved.")
        pending = None
    else:
        # Charge all reservations. Actual execution never returns to an earlier plan row.
        pending = coordinated(rank, lambda: ledger.get("pending_rollback"))
        if pending is not None and pending["phase"] != name:
            raise ValueError("An unfinished rollback belongs to a different phase")
        checkpoint = coordinated(rank, lambda: (read_json(manager.durable / "safe_best.json")
                                                 if pending else latest_recovery(manager)))
        if checkpoint is None:
            progress = {"attempt_cursor": 0, "update": 0, "lr_multiplier": 1.0, "warning_streak": 0}
            manager.save("durable", "initial", progress=progress,
                         expected_weights_sha256=origin["weights_sha256"])
        else:
            progress = all_ranks(lambda: restore(manager, checkpoint, device))
            if pending is None:
                coordinated(rank, lambda: ledger.recover(name, progress["attempt_cursor"], "resume"))
    cursor = coordinated(rank, lambda: ledger.cursor(name))

    def save(kind, tag):
        manager.scheduler_state = scheduler.state(progress["update"])
        return manager.save(kind, tag, progress=dict(progress))

    def do_retention():
        with console.phase(f"{name} retention scoring"):
            return coordinated(rank, lambda: retention_gate(
                retention(model, data.panels, device, deadline), base_ce))

    def do_eval():
        with console.phase(f"{name} native generation and public scoring"):
            return coordinated(rank, lambda: evaluate(model, tokenizer, controls, device, cfg,
                                                         min(deadline, time.monotonic()+16*60)))

    def export(tag, final=False):
        with console.phase(f"Export {name}/{tag}"):
            def save_export():
                module = model.module if hasattr(model, "module") else model
                result = manager.export(tag, dict(progress), final=final)
                return {**result, "weights_sha256": weights_digest(module.state_dict())}
            return coordinated(rank, save_export)

    def restore_safe(reason):
        safe = coordinated(rank, lambda: read_json(manager.durable / "safe_best.json"))
        restored = all_ranks(lambda: restore(manager, safe, device))
        coordinated(rank, lambda: ledger.recover(name, restored["attempt_cursor"], reason))
        return restored

    def finish(reason, gate=None, evaluation=None):
        native = export(name, final=True)
        result = {"phase": name, "reason": reason, "native": native, "retention": gate,
                  "evaluation": evaluation, "retained_updates": progress["update"],
                  "reserved_attempts": coordinated(rank, lambda: ledger.cursor(name))}
        coordinated(rank, lambda: ledger.set(f"result_{name}", result))
        return result

    def complete_rollback(pending):
        nonlocal progress
        progress = restore_safe("rollback")
        if pending["terminal"]:
            return finish(pending["reason"], pending["gate"], pending.get("evaluation"))
        progress["lr_multiplier"] = min(.5, progress["lr_multiplier"])
        progress["warning_streak"] = 0
        save("recovery", f"rollback-{pending['attempt'] + 1}")
        coordinated(rank, lambda: ledger.set("pending_rollback", None))
        return None

    def pause(step, error):
        message = {"phase": name, "reason": "continuation_paused", "attempt": step,
                   "reserved_attempts": coordinated(rank, lambda: ledger.cursor(name)),
                   "retained_updates": progress["update"], "error": f"{type(error).__name__}: {error}",
                   "action": "resume_saved_recovery"}
        def record_pause():
            ledger.set("r5_pause_time", time.time())
            atomic_json(output / f"pause-at-{step:07d}.json", message)
        coordinated(rank, record_pause)
        if rank == 0:
            console.line(f"SFT paused at {step} with recovery preserved: {error}")
        return message

    def sft_boundary(step):
        nonlocal progress
        final_step = step == len(updates)
        try:
            gate = do_retention()
        except RuntimeError as error:
            if str(error).startswith("FloatingPointError:"):
                if rank == 0:
                    console.line(f"Safety {step} | formal_retention | observed=nonfinite | "
                                 "baseline=Base | max=0.05 | FAIL | hard | stop_and_restore")
                rollback = {"phase": name, "attempt": step-1, "gate": None, "terminal": True,
                            "reason": "nonfinite_retention"}
                coordinated(rank, lambda: ledger.begin_rollback(rollback))
                return complete_rollback(rollback)
            raise
        if not gate["formal_pass"]:
            previous = coordinated(rank, lambda: ledger.get("rollback_used"))
            terminal = previous is not None or final_step
            action = "stop_and_restore" if terminal else "rollback_and_resume_reduced_lr"
            if rank == 0:
                console.line(f"Safety {step} | formal_retention | observed={gate['max']:.6f} | "
                             f"baseline=Base | max=0.05 | FAIL | hard | {action}")
            rollback = {"phase": name, "attempt": step-1, "gate": gate, "terminal": terminal,
                        "reason": "second_retention_breach" if previous is not None else "retention_rollback_at_end"}
            coordinated(rank, lambda: ledger.begin_rollback(rollback))
            return complete_rollback(rollback)

        progress["warning_streak"] = progress["warning_streak"] + 1 if gate["level"] == "warning" else 0
        reduce_lr = gate["max"] >= .048 or progress["warning_streak"] >= 2
        if reduce_lr:
            progress["lr_multiplier"] = min(.5, progress["lr_multiplier"])
        if rank == 0:
            action = "reduce_lr_and_evaluate" if reduce_lr else "preserve_snapshot_and_evaluate"
            console.line(f"Safety {step} | formal_retention | observed={gate['max']:.6f} | "
                         f"baseline=Base | max=0.05 | PASS | hard | {action}")
        with console.phase(f"SFT safety snapshot at {step}"):
            export(f"safety-{step}" if step == cfg["safety_updates"] else f"retention-safe-{step}")
        candidate = do_eval()
        if fixture and not candidate.get("historical_health"):
            monitor = {"action": "continue", "streaks": {}, "checks": [], "hard": False}
        else:
            monitor = boundary_decision(candidate, reference, progress.get("behavior_streaks", {}), final_step)
        action = monitor["action"]
        if rank == 0:
            log_checks(console, step, "Behavior", monitor["checks"], action)
        if final_step and monitor["checks"]:
            candidate["final_review"] = final_checks(candidate, reference, monitor)
            if rank == 0:
                log_checks(console, step, "Final review", candidate["final_review"]["checks"],
                           candidate["final_review"]["status"])
        report = json_safe({"attempt": step, "retention": gate, "behavior": monitor, "evaluation": candidate})
        coordinated(rank, lambda: atomic_json(output / "boundaries" / f"attempt-{step:07d}.json", report))
        candidate = report["evaluation"]

        if final_step:
            return finish("planned_capacity", gate, candidate)
        if action in {"stop_severe_behavior", "stop_persistent_regression"}:
            rollback = {"phase": name, "attempt": step-1, "gate": gate, "terminal": True,
                        "reason": action, "evaluation": candidate}
            coordinated(rank, lambda: ledger.begin_rollback(rollback))
            return complete_rollback(rollback)
        if action == "continue_at_reduced_lr":
            progress["lr_multiplier"] = min(.5, progress["lr_multiplier"])
        progress["behavior_streaks"] = monitor["streaks"]
        progress.pop("pending_evaluation")
        save("durable" if action == "continue" else "recovery", f"boundary-{step:07d}")
        return None

    def run_sft_boundary(step):
        try:
            return sft_boundary(step)
        except Exception as error:
            return pause(step, error)

    if pending is not None:
        try:
            result = complete_rollback(pending)
        except Exception as error:
            if name != "sft":
                raise
            return pause(pending["attempt"] + 1, error)
        if result is not None:
            return result

    if name == "sft" and (due := progress.get("pending_evaluation")) is not None:
        result = run_sft_boundary(due)
        if result is not None:
            return result

    weights = {"prose": .85, "replay": .15} if name == "cpt" else {"sft": .60, "replay": .40}
    calibration_times = []
    skip_streak = coordinated(rank, lambda: ledger.get(f"amp_skip_streak_{name}")) or 0
    if skip_streak >= cfg.get("max_consecutive_amp_skips", 4):
        progress = restore_safe("rollback")
        return finish("repeated_amp_overflow")
    for idx in range(cursor, len(updates)):
        if time.monotonic() >= train_deadline:
            progress = restore_safe("timeout")
            return finish("training_deadline")
        item = updates[idx]
        receipt = _receipt(data, [item], cfg["replay_context"])
        coordinated(rank, lambda: ledger.reserve(name, idx, receipt))
        optimizer.zero_grad(set_to_none=True)
        lr = scheduler.lr(progress["update"], progress["lr_multiplier"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        start = time.monotonic()
        try:
            counts, diagnostics = backward_update(model, local_steps(data, item, cfg, rank), weights,
                                        scaler, device, precision, len(CAPS), world)
            replay_expected = sum(receipt["replay"].values())
            expected = receipt["streams"]
            if (counts["replay"] != replay_expected
                    or counts["prose"] != expected.get("cpt_targets", 0)
                    or counts["sft"] != expected.get("answer", 0) + expected.get("eos", 0)):
                raise ValueError("Actual distributed loss targets differ from preflight")
            if name == "sft" and any(not math.isfinite(value) for pair in diagnostics.values() for value in pair):
                if rank == 0:
                    console.line("Safety | finite_training_loss | observed=nonfinite | "
                                 "baseline=finite | threshold=finite | FAIL | hard | stop_and_restore")
                recovery = {"phase": name, "attempt": idx, "gate": None, "terminal": True,
                            "reason": "nonfinite_training_loss"}
                coordinated(rank, lambda: ledger.begin_rollback(recovery))
                return complete_rollback(recovery)
            skipped, _ = optimizer_step(model, optimizer, scaler, device, 1.0)
            if name == "sft" and not skipped:
                with torch.no_grad():
                    # One collective scalar per rank after validating the FP32 update.
                    finite = torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all()
                from fcl03.dist_utils import all_reduce_sum
                if all_reduce_sum((~finite).to(torch.int32)).item():
                    if rank == 0:
                        console.line("Safety | finite_model_weights | observed=nonfinite | "
                                     "baseline=finite | threshold=finite | FAIL | hard | stop_and_restore")
                    recovery = {"phase": name, "attempt": idx, "gate": None, "terminal": True,
                                "reason": "nonfinite_model_weights"}
                    coordinated(rank, lambda: ledger.begin_rollback(recovery))
                    return complete_rollback(recovery)
        except CoordinatedOutOfMemory:
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            progress = restore_safe("oom")
            return finish("geometry_oom")
        skip_streak = skip_streak + 1 if skipped else 0
        coordinated(rank, lambda: ledger.complete(name, idx, skipped, skip_streak=skip_streak))
        if skip_streak >= cfg.get("max_consecutive_amp_skips", 4):
            if rank == 0:
                console.line(f"Safety | consecutive_amp_skips | observed={skip_streak} | baseline=0 | "
                             f"max_exclusive={cfg.get('max_consecutive_amp_skips', 4)} | FAIL | hard | stop_and_restore")
            progress = restore_safe("rollback")
            return finish("repeated_amp_overflow")
        progress["attempt_cursor"] = idx + 1
        progress["update"] += int(not skipped)
        elapsed = time.monotonic() - start
        if len(calibration_times) < 5:
            calibration_times.append(elapsed)
            if rank == 0:
                console.line(f"{name} calibration {len(calibration_times)}/5 | {elapsed:.2f}s "
                             f"| exact targets {counts} | AMP skipped {skipped}")
            if len(calibration_times) == 5:
                planned = sum(calibration_times[1:]) / 4 * (len(updates) - idx - 1)
                coordinated(rank, lambda: ledger.set(f"calibration_{name}",
                            {"first_five_seconds": calibration_times,
                             "remaining_training_seconds_estimate": planned}))
        if rank == 0:
            console.set_progress(f"{name} attempt {idx+1}/{len(updates)} | "
                                 f"retained optimizer updates {progress['update']}")
            if (idx + 1) % 10 == 0:
                console.line(f"{name} | attempt {idx+1}/{len(updates)} | LR {lr:.3g}")
        step = idx + 1
        if name == "sft" and (step in (len(updates), cfg["safety_updates"])
                              or step % cfg["retention_updates"] == 0):
            progress["pending_evaluation"] = step
            try:
                save("recovery", f"pending-eval-{step:07d}")
            except (RuntimeError, OSError) as error:
                return pause(step, error)
            result = run_sft_boundary(step)
            if result is not None:
                return result
            continue
        try:
            final_step = idx + 1 == len(updates)
            safety_boundary = name == "sft" and idx + 1 == cfg["safety_updates"]
            if final_step or safety_boundary or (idx + 1) % cfg["retention_updates"] == 0:
                gate = do_retention()
                if rank == 0:
                    console.line(f"{name} retention | {gate['level']} | max drift {gate['max']:+.5f}")
                if not gate["formal_pass"]:
                    previous = coordinated(rank, lambda: ledger.get("rollback_used"))
                    pending = {"phase": name, "attempt": idx, "gate": gate,
                               "terminal": previous is not None or final_step,
                               "reason": ("second_retention_breach" if previous is not None
                                          else "retention_rollback_at_end")}
                    coordinated(rank, lambda: ledger.begin_rollback(pending))
                    restored = complete_rollback(pending)
                    if restored is not None:
                        return restored
                    continue
                progress["warning_streak"] = (progress["warning_streak"] + 1
                                              if gate["level"] == "warning" else 0)
                if gate["max"] >= .048 or progress["warning_streak"] >= 2:
                    progress["lr_multiplier"] = min(.5, progress["lr_multiplier"])
                periodic_health = final_step or safety_boundary or (idx + 1) % cfg["health_updates"] == 0
                candidate = do_eval() if periodic_health else None
                if candidate is not None and not health(candidate, reference, fixture=fixture):
                    if name == "sft":
                        export(f"review-required-{idx+1}")
                    progress = restore_safe("rollback")
                    return finish("generation_or_public_gate", gate, candidate)
                if candidate is not None:
                    save("durable", f"validated-{idx+1}")
                    if safety_boundary:
                        export(f"safety-{idx+1}")
                    if not final_step and name == "main":
                        best = coordinated(rank, lambda: ledger.get("main_best_ce"))
                        score = candidate["public"].get("ml", {}).get("answers", 0)
                        if best is None or score < best:
                            if best is None:
                                export(f"first-validated-{idx+1}")
                            export("best-intermediate")
                            coordinated(rank, lambda: ledger.set("main_best_ce", score))
                if final_step:
                    return finish("planned_capacity", gate, candidate)
            if (idx + 1) % cfg["regular_checkpoint_updates"] == 0:
                save("recovery", f"a{idx+1:07}")
        except RuntimeError as exc:
            if not str(exc).startswith("TimeoutError:"):
                raise
            progress = restore_safe("timeout")
            return finish("evaluation_deadline")
    # Enter here when a crash consumed the final reservation without a final result.
    progress = restore_safe("resume")
    return finish("capacity_exhausted_after_interruption")


def latest_recovery(manager):
    candidates = [p for p in (manager.recovery / "latest.json", manager.durable / "safe_best.json")
                  if p.exists()]
    if not candidates:
        return None
    ordered = sorted(candidates, key=lambda x: x.stat().st_mtime_ns, reverse=True)
    for pointer in ordered:
        receipt = read_json(pointer)
        file = pointer.parent / receipt["file"]
        if (file.is_file() and file.with_suffix(".json").is_file()
                and file_sha256(file) == receipt["sha256"]):
            return receipt
    raise ValueError("No authenticated current recovery checkpoint remains")


def authenticate_inputs(data, cfg, parent, base, controls, fixture):
    if file_sha256(data.root / "tokenizer.json") != cfg["tokenizer_sha256"]:
        raise ValueError("Frozen tokenizer SHA-256 mismatch")
    parent_path = Path(parent)
    base_path = Path(base)
    receipt = read_json(parent_path.with_suffix(".json"))
    expected = cfg["parent_weights_sha256"]
    if cfg.get("parent_sha256", receipt["sha256"]) != receipt["sha256"]:
        raise ValueError("Wrong parent archive SHA-256")
    if receipt["weights_sha256"] != expected:
        raise ValueError("Wrong parent weight identity")
    if weights_digest(starting_weights(parent_path, receipt["sha256"], cfg["model"])) != expected:
        raise ValueError("Authenticated parent tensor digest mismatch")
    starting_weights(base_path, cfg["base_sha256"], cfg["model"])
    control_sha = None
    if not fixture:
        if controls is None or not cfg.get("controls_sha256"):
            raise ValueError("Frozen public and historical evaluation controls have no release pin")
        lock = controls / "controls.json"
        control_sha = file_sha256(lock)
        if control_sha != cfg["controls_sha256"]:
            raise ValueError("Frozen evaluation lock SHA-256 mismatch")
        verify_contents(controls, read_json(lock)["files"], exempt=("controls.json",))
    return {**receipt, "path": str(parent_path.resolve())}, control_sha


def campaign_identity(cfg, data, preflight, parent_sha, control_sha):
    return {"campaign": cfg["id"], "configuration": digest(cfg),
            "corpus": file_sha256(data.root / "corpus.json"), "plan": preflight["plan_sha256"],
            "parent": parent_sha, "controls": control_sha}


def run(cfg, data, phases, preflight, output, parent_file, base_file, controls, *, fixture=False):
    _, rank, world, device = init_distributed("gloo" if fixture else "nccl", timeout_minutes=6 if fixture else 20)
    if world != cfg["world"] or (not fixture and (device.type != "cuda" or world != 2)):
        raise RuntimeError("Production requires two CUDA DDP ranks")
    if fixture:
        device = torch.device("cpu")
    precision = amp_dtype(device, cfg.get("precision", "fp16"))
    free, _ = torch.cuda.mem_get_info(device) if device.type == "cuda" else (0, 0)
    if rank == 0:
        print(f"Distributed startup | ranks {world} | device {device} | "
              f"precision {precision or 'fp32'} | initial VRAM free {free:,}", flush=True)
    lock = None
    ledger = None
    try:
        def create_run():
            nonlocal lock, ledger
            lock = (output / "campaign.lock").open("a+b")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            parent, control_sha = authenticate_inputs(data, cfg, parent_file, base_file, controls, fixture)
            identity = campaign_identity(cfg, data, preflight, parent["sha256"], control_sha)
            if cfg.get("startup_diagnostics") and not fixture and not (output / "exposure.sqlite3").is_file():
                raise ValueError("Startup exposure ledger is missing")
            ledger = Ledger(output / "exposure.sqlite3", identity)
            if cfg.get("startup_diagnostics") and not fixture:
                ledger.require_startup_success(phases["startup"])
            reopening = r4_pending(ledger, cfg, phases.get("sft", []))
            if reopening is not None or ledger.get("r5_resume") is not None:
                check_charged_prefix(ledger, data, phases["sft"], cfg["replay_context"],
                                     prefix=(ledger.get("r5_resume") or {}).get("cursor", ledger.cursor("sft")))
            created = resumed_clock(ledger, reopening is not None)
            return parent, identity, created, None if reopening is not None else ledger.get("terminal")
        parent, identity, created, terminal = coordinated(rank, create_run)
        if terminal is not None:
            return terminal
        deadline = time.monotonic() + max(0, created + cfg["max_attempt_hours"] * 3600 - time.time())
        train_deadline = deadline - cfg["export_reserve_minutes"] * 60
        if time.monotonic() >= train_deadline:
            raise TimeoutError("Training deadline expired before startup")
        tokenizer = Tokenizer.from_file(str(data.root / "tokenizer.json"))
        torch.manual_seed(cfg["seed"])
        model = build_model(cfg["model"], training=True).to(device)
        if world > 1:
            model = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda"
                                             else None, broadcast_buffers=False)
        console = CampaignConsole(lambda message: print(message, flush=True), interval_seconds=30)
        from contextlib import nullcontext
        with (console.active() if rank == 0 else nullcontext()):
            with console.phase("Base and authenticated parent evaluation"):
                baseline = coordinated(rank, lambda: ledger.get("baseline"))
                if baseline is None:
                    if cfg.get("startup_diagnostics") and not fixture:
                        formal = coordinated(rank, lambda: ledger.get("startup_retention"))
                        if not formal or not formal["gate"]["formal_pass"]:
                            raise ValueError("The complete startup retention baseline is missing or failed")
                        base_ce, parent_gate = formal["base"], formal["gate"]
                        all_ranks(lambda: load_native(model, parent_file, parent["sha256"], cfg))
                    else:
                        all_ranks(lambda: load_native(model, base_file, cfg["base_sha256"], cfg))
                        base_ce = coordinated(rank, lambda: retention(model, data.panels, device, deadline))
                        all_ranks(lambda: load_native(model, parent_file, parent["sha256"], cfg))
                        parent_ce = coordinated(rank, lambda: retention(model, data.panels, device, deadline))
                        parent_gate = retention_gate(parent_ce, base_ce)
                        if not parent_gate["formal_pass"]:
                            raise RuntimeError(f"Parent failed formal retention: {parent_gate}")
                    parent_eval = coordinated(rank, lambda: evaluate(
                        model, tokenizer, controls, device, cfg, deadline))
                    baseline = {"base": base_ce, "parent_retention": parent_gate, "parent": parent_eval}
                    coordinated(rank, lambda: ledger.set("baseline", baseline))
            results = {}
            runtime = (cfg, data, model, tokenizer, controls, output, identity, ledger, rank,
                       world, device, precision, console, train_deadline, deadline, fixture)

            def terminal_result(reason, selected=None):
                final = {"reason": reason, "selected": selected, "stages": results,
                         "baseline": baseline, "historical_replay": {
                             d: {key: value for key, value in e.items() if key != "intervals"}
                             for d, e in data.replay_info.items()}}
                def persist():
                    final["exposure"] = ledger.totals()
                    if ledger.get("r5_resume") is not None:
                        final["resume"] = ledger.get("r5_resume")
                    atomic_json(output / "terminal.json", final)
                    ledger.set("terminal", final)
                    return final
                return coordinated(rank, persist)

            if cfg.get("sft_first"):
                with console.phase("Answer-only SFT and authentic replay"):
                    result = run_phase("sft", phases["sft"], parent, baseline["parent"],
                                       baseline["base"], runtime)
                results["sft"] = result
                if result["reason"] == "continuation_paused":
                    return result
                acceptance = ((result.get("evaluation") or {}).get("final_review")
                              if result["reason"] == "planned_capacity" else None)
                if acceptance is None:
                    acceptance = promotion_status(result, baseline["parent"])
                history_note = controls / "historical/comparison_baselines.json" if controls is not None else None
                if history_note is not None and history_note.is_file() and result.get("retention"):
                    archived = read_json(history_note)["checkpoints"]
                    drift = result["retention"]["drift"]
                    acceptance["retention_delta_vs_historical"] = {
                        label: {pane: {d: drift[pane][d]-scores["formal_drift"][pane][d]
                                       for d in drift[pane]} for pane in drift}
                        for label,scores in archived.items()}
                coordinated(rank, lambda: atomic_json(output / "candidate_acceptance.json", acceptance))
                return terminal_result(f"sft: {result['reason']} ({acceptance['status']})", result["native"])

            for phase in ("direct", "cpt", "matched"):
                origin = results["cpt"]["native"] if phase == "matched" else parent
                with console.phase(phase):
                    result = run_phase(phase, phases[phase], origin, baseline["parent"],
                                       baseline["base"], runtime)
                results[phase] = result
                if result["reason"] != "planned_capacity":
                    return terminal_result(f"{phase}: {result['reason']}", result["native"])
            if any(results[arm]["retained_updates"] != len(phases[arm]) for arm in ("direct", "matched")):
                return terminal_result("matched_arm_optimizer_exposure_differs")
            winner = choose_main(results["direct"]["evaluation"], results["matched"]["evaluation"],
                                 baseline["parent"], fixture)
            if winner is None:
                return terminal_result("no_candidate_passed_promotion")
            with console.phase("main"):
                result = run_phase("main", phases["main"], results[winner]["native"],
                                   results[winner]["evaluation"], baseline["base"], runtime)
            results["main"] = result
            return terminal_result(f"main: {result['reason']}", result["native"])
    finally:
        if ledger is not None:
            ledger.db.close()
        if lock is not None:
            lock.close()
        cleanup()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "startup-check", "campaign"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--controls", type=Path)
    args = parser.parse_args(argv)
    cfg = read_json(args.config)
    data = Data(args.data)
    phases, receipt = inspect(data, cfg)
    args.output.mkdir(parents=True, exist_ok=True)
    if int(os.environ.get("RANK", "0")) == 0:
        atomic_json(args.output / "preflight.json", receipt)
        print(receipt, flush=True)
    if args.mode == "preflight":
        return 0
    if receipt["blockers"]:
        if int(os.environ.get("RANK", "0")) == 0:
            atomic_json(args.output / "blocked.json", {"reason": "production_preflight_blocked",
                                                        "blockers": receipt["blockers"]})
        print("Production gate blocked. See preflight.json.", file=sys.stderr, flush=True)
        return 2
    data.launch_gate()
    if args.parent is None or args.base is None:
        parser.error("--parent and --base are required for a cleared release")
    if args.mode == "startup-check":
        if cfg.get("sft_first"):
            from .startup import startup
            startup(cfg, data, phases, receipt, args.output, args.parent, args.base, args.controls)
            return 0
        authenticate_inputs(data, cfg, args.parent, args.base, args.controls, False)
        if torch.cuda.device_count() != 2 or not torch.distributed.is_nccl_available():
            raise RuntimeError("Two CUDA devices and NCCL are required")
        for i in range(2):
            print(torch.cuda.get_device_name(i), amp_dtype(torch.device("cuda", i), cfg.get("precision", "fp16")))
        return 0
    if cfg.get("sft_first"):
        startup_receipt = args.output / "cuda_startup.json"
        if not startup_receipt.is_file():
            raise RuntimeError("A matching successful CUDA startup receipt is required")
        check = read_json(startup_receipt)
        identity = {"plan_sha256": receipt["plan_sha256"], "configuration_sha256": digest(cfg),
                    "corpus_sha256": file_sha256(data.root / "corpus.json"),
                    "parent_sha256": cfg["parent_sha256"], "controls_sha256": cfg["controls_sha256"]}
        if check.get("passed") is not True or any(check.get(key) != value for key, value in identity.items()):
            raise RuntimeError("A matching successful CUDA startup receipt is required")
    result = run(cfg, data, phases, receipt, args.output, args.parent, args.base, args.controls)
    print(result["reason"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
