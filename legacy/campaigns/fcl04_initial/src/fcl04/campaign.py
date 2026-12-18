"""Run the immutable capacity plan with durable retention-safe recovery."""
import argparse
from dataclasses import asdict
import fcntl
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn.parallel import DistributedDataParallel

from fcl03.checkpointing import (CheckpointManager, atomic_json, file_sha256, load_checkpoint,
                                 restore_training_state, starting_weights, weights_digest)
from fcl03.dist_utils import broadcast_object, cleanup, init_distributed
from fcl03.engine import UpdateScheduler
from fcl03.modeling import build_model, split_weight_decay
from fcl03.objectives import CoordinatedOutOfMemory, backward_update, optimizer_step
from fcl03.visibility import CampaignConsole
from .data import CAPS, Data, _receipt, digest, local_steps, make_schedule, read_json, verify_contents
from .gates import choose_main, evaluate, health, retention, retention_gate
from .ledger import Ledger


def inspect(data, cfg):
    for key in ("sft_context", "cpt_context", "replay_context"):
        extra = int(key == "replay_context")
        if not 2 <= cfg[key] <= cfg["model"]["context_length"] - extra:
            raise ValueError(f"Invalid model context geometry: {key}")
    phases, receipts = make_schedule(data, cfg)
    if phases["direct"] != phases["matched"]:
        raise ValueError("Matched SFT schedule differs by arm")
    plan = digest({name: [asdict(row) for row in rows] for name, rows in phases.items()})
    blockers = list(data.manifest["blockers"])
    if data.manifest["role"] != "production":
        blockers.append("Dataset role is " + data.manifest["role"])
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


def load_native(model, file, sha, cfg):
    state = starting_weights(file, sha, cfg["model"])
    module = model.module if hasattr(model, "module") else model
    module.load_state_dict(state, strict=True)


def run_phase(name, updates, origin, reference, base_ce, runtime):
    (cfg, data, model, tokenizer, controls, output, identity, ledger, rank, world, device,
     precision, console, train_deadline, deadline, fixture) = runtime
    stage_id = {**identity, "phase": name, "origin_sha": origin["sha256"]}
    checkpoint_root = output / name

    status = coordinated(rank, lambda: ledger.get(f"result_{name}"))
    if status is not None:
        return status
    seed = cfg["seed"] + {"direct": 1, "matched": 1, "cpt": 2, "main": 3}[name] + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    load_native(model, Path(origin["path"]), origin["sha256"], cfg)
    optimizer = torch.optim.AdamW(split_weight_decay(model), lr=cfg["sft_peak_lr"],
                                  betas=(.9, .95), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == torch.float16, init_scale=1024)
    peak = cfg["cpt_peak_lr"] if name == "cpt" else cfg["sft_peak_lr"]
    scheduler = UpdateScheduler({"optimizer.peak_lr": peak, "optimizer.floor_lr": peak * .15,
                                 "optimizer.warmup_fraction": .05, "optimizer.warmup_cap_updates": 250},
                                len(updates))
    manager = CheckpointManager(checkpoint_root, model, optimizer, scheduler.state(0), scaler,
                                stage_id, rank, world, device, cfg["base_sha256"],
                                cfg["disk_cap_bytes"])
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
        progress = restore(manager, checkpoint, device)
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
            return coordinated(rank, lambda: evaluate(model, tokenizer, controls, device, cfg, deadline))

    def export(tag, final=False):
        with console.phase(f"Export {name}/{tag}"):
            def save_export():
                module = model.module if hasattr(model, "module") else model
                result = manager.export(tag, dict(progress), final=final)
                return {**result, "weights_sha256": weights_digest(module.state_dict())}
            return coordinated(rank, save_export)

    def restore_safe(reason):
        safe = coordinated(rank, lambda: read_json(manager.durable / "safe_best.json"))
        restored = restore(manager, safe, device)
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
            return finish(pending["reason"], pending["gate"])
        progress["lr_multiplier"] = min(.5, progress["lr_multiplier"])
        progress["warning_streak"] = 0
        save("recovery", f"rollback-{pending['attempt'] + 1}")
        coordinated(rank, lambda: ledger.set("pending_rollback", None))
        return None

    if pending is not None:
        restored = complete_rollback(pending)
        if restored is not None:
            return restored

    weights = {"prose": .85, "replay": .15} if name == "cpt" else {"sft": .60, "replay": .40}
    calibration_times = []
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
            counts, _ = backward_update(model, local_steps(data, item, cfg, rank), weights,
                                        scaler, device, precision, len(CAPS), world)
            replay_expected = sum(receipt["replay"].values())
            expected = receipt["streams"]
            if (counts["replay"] != replay_expected
                    or counts["prose"] != expected.get("cpt_targets", 0)
                    or counts["sft"] != expected.get("answer", 0) + expected.get("eos", 0)):
                raise ValueError("Actual distributed loss targets differ from preflight")
            skipped, _ = optimizer_step(model, optimizer, scaler, device, 1.0)
        except CoordinatedOutOfMemory:
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            progress = restore_safe("oom")
            return finish("geometry_oom")
        coordinated(rank, lambda: ledger.complete(name, idx, skipped))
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
        try:
            final_step = idx + 1 == len(updates)
            if final_step or (idx + 1) % cfg["retention_updates"] == 0:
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
                periodic_health = final_step or (idx + 1) % cfg["health_updates"] == 0
                candidate = do_eval() if periodic_health else None
                if candidate is not None and not health(candidate, reference, fixture=fixture):
                    progress = restore_safe("rollback")
                    return finish("generation_or_public_gate", gate, candidate)
                if candidate is not None:
                    save("durable", f"validated-{idx+1}")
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


def run(cfg, data, phases, preflight, output, parent_file, base_file, controls, *, fixture=False):
    _, rank, world, device = init_distributed("gloo" if fixture else "nccl", timeout_minutes=6)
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
            identity = {"campaign": cfg["id"], "configuration": digest(cfg),
                        "corpus": file_sha256(data.root / "corpus.json"), "plan": preflight["plan_sha256"],
                        "parent": parent["sha256"], "controls": control_sha}
            ledger = Ledger(output / "exposure.sqlite3", identity)
            return parent, identity, ledger.get("created"), ledger.get("terminal")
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
                    load_native(model, base_file, cfg["base_sha256"], cfg)
                    base_ce = coordinated(rank, lambda: retention(model, data.panels, device, deadline))
                    load_native(model, parent_file, parent["sha256"], cfg)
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
                    atomic_json(output / "terminal.json", final)
                    ledger.set("terminal", final)
                    return final
                return coordinated(rank, persist)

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
        authenticate_inputs(data, cfg, args.parent, args.base, args.controls, False)
        if torch.cuda.device_count() != 2 or not torch.distributed.is_nccl_available():
            raise RuntimeError("Two CUDA devices and NCCL are required")
        for i in range(2):
            print(torch.cuda.get_device_name(i), amp_dtype(torch.device("cuda", i), cfg.get("precision", "fp16")))
        return 0
    result = run(cfg, data, phases, receipt, args.output, args.parent, args.base, args.controls)
    print(result["reason"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
