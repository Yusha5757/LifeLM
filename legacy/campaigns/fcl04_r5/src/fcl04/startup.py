"""Two-rank startup with frozen diagnostics, original retention and immutable spend."""
from contextlib import ExitStack
from dataclasses import asdict
import fcntl
import hashlib
import math
from pathlib import Path
import shutil
import statistics
import time

import torch
from torch.nn.parallel import DistributedDataParallel

from tokenizers import Tokenizer

from fcl03.checkpointing import atomic_json, file_sha256, weights_digest
from fcl03.dist_utils import all_gather_object, all_reduce_sum, cleanup, init_distributed
from fcl03.modeling import build_model, split_weight_decay
from fcl03.objectives import backward_update, optimizer_step
from fcl03.visibility import CampaignConsole
from .cuda_parity import compare
from .data import CAPS, _receipt, digest, local_steps, read_json
from .gates import evaluate, retention, retention_gate
from .ledger import Ledger


def check_retention_geometry(data):
    origin = read_json(data.root / "eval/retention-origin.json")
    if origin["threshold"] != .05 or origin["targets_per_window"] != 512:
        raise ValueError("Historical retention definition changed")
    for panel, domains in data.panels.items():
        for name, tokens in domains.items():
            spec = origin["panels"][panel][name]
            if tokens.shape != (32, 513) or file_sha256(data.root / "eval" / spec["file"]) != spec["sha256"]:
                raise ValueError(f"Historical retention geometry or hash differs: {panel}/{name}")
            for window, row in zip(tokens, spec["windows"], strict=True):
                if hashlib.sha256(window.tobytes()).hexdigest() != row["input_sha256"]:
                    raise ValueError(f"Historical retention window changed: {row['id']}")
    return origin


def full_baseline(model, data, cfg, base_file, parent, device, deadline):
    from .campaign import load_native

    origin = check_retention_geometry(data)
    load_native(model, base_file, cfg["base_sha256"], cfg)
    base = retention(model, data.panels, device, deadline)
    errors = {}
    for panel, domains in base.items():
        errors[panel] = {}
        for domain, score in domains.items():
            frozen = origin["panels"][panel][domain]["windows"]
            delta = max(abs(x - row["base_mean_nll"]) for x,row in zip(score["window_ce"], frozen, strict=True))
            if score["tokens"] != 32*512 or not delta <= .002:
                raise ValueError(f"Base retention disagrees with the archived formula: {panel}/{domain} ({delta:.6g})")
            errors[panel][domain] = delta
    load_native(model, Path(parent["path"]), parent["sha256"], cfg)
    current = retention(model, data.panels, device, deadline)
    gate = retention_gate(current, base)
    return {"base": base, "s075": current, "gate": gate, "base_window_max_error": errors,
            "geometry": {"windows_per_panel_domain": 32, "positions_per_window": 513, "dtype": "float32"}}


def prior_startup(ledger):
    rows = ledger.startup_state()
    if rows != [(i, "diagnostic_discarded") for i in range(len(rows))] or len(rows) > 4:
        raise RuntimeError("A diagnostic reservation was previously interrupted or skipped and remains spent")
    return [ledger.get(f"startup_result_{i}") for i in range(len(rows))]


def startup(cfg, data, phases, preflight, output, parent_file, base, controls):
    from .campaign import all_ranks, amp_dtype, authenticate_inputs, campaign_identity, coordinated, load_native

    if torch.cuda.device_count() != 2 or not torch.distributed.is_nccl_available():
        raise RuntimeError("Production startup requires two visible CUDA devices with NCCL")
    _, rank, world, device = init_distributed("nccl", timeout_minutes=20)
    lock = ledger = None
    heartbeat = ExitStack()
    console = CampaignConsole(lambda msg: print(msg, flush=True), interval_seconds=30)
    try:
        if rank == 0:
            heartbeat.enter_context(console.active())
            console.set_progress("Authenticating release, replay and checkpoint identities")
        if world != 2:
            raise RuntimeError("Use torch.distributed.run with exactly two local ranks")
        def open_run():
            nonlocal lock, ledger
            lock = (output / "campaign.lock").open("a+b")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            parent, controls_sha = authenticate_inputs(data, cfg, parent_file, base, controls, False)
            identity = campaign_identity(cfg, data, preflight, parent["sha256"], controls_sha)
            ledger = Ledger(output / "exposure.sqlite3", identity)
            return parent, identity, ledger.get("created")

        parent, identity, created = coordinated(rank, open_run)
        cached = coordinated(rank, lambda: ledger.get("startup_passed"))
        profile = all_gather_object({"name": torch.cuda.get_device_name(device),
                                     "capability": list(torch.cuda.get_device_capability(device))})
        if cached:
            if cached["device_profile"] != profile or cached["torch"] != str(torch.__version__):
                raise RuntimeError("Saved startup applies to a different accelerator or Torch version")
            coordinated(rank, lambda: ledger.require_startup_success(phases["startup"]))
            coordinated(rank, lambda: atomic_json(output / "cuda_startup.json", cached))
            return cached
        previous = coordinated(rank, lambda: prior_startup(ledger))
        if cfg["disk_cap_bytes"] < cfg["checkpoint_reserve_bytes"]:
            raise ValueError("Configured disk cap is below the checkpoint reserve")
        def ensure_disk():
            if shutil.disk_usage(output).free < cfg["checkpoint_reserve_bytes"]:
                raise OSError("Insufficient storage for atomic recovery and native exports")
        coordinated(rank, ensure_disk)
        precision = amp_dtype(device, cfg.get("precision", "fp16"))
        if any(x["capability"][0] < 8 for x in profile) and precision != torch.float16:
            raise RuntimeError("T4-class GPUs require FP16 for this campaign")
        deadline = time.monotonic() + max(0, created + cfg["max_attempt_hours"]*3600 - time.time())
        torch.manual_seed(cfg["seed"])
        device_sum = torch.tensor(rank+1, dtype=torch.int32, device=device)
        if all_reduce_sum(device_sum).item() != 3:
            raise ValueError("CUDA collective returned an incorrect sum")
        model = build_model(cfg["model"], training=True).to(device)
        formal = coordinated(rank, lambda: ledger.get("startup_retention"))
        if formal is None:
            def measure_retention():
                begin = time.monotonic()
                console.set_progress("Evaluating complete Base and s075 retention panels")
                result = full_baseline(model, data, cfg, base, parent, device, min(deadline, begin+16*60))
                result["seconds"] = time.monotonic()-begin
                return result
            formal = coordinated(rank, measure_retention)
            coordinated(rank, lambda: ledger.set("startup_retention", formal))
        coordinated(rank, lambda: atomic_json(output / "startup_retention.json", formal))
        if not formal["gate"]["formal_pass"]:
            raise RuntimeError(f"The parent failed formal retention: {formal['gate']}")
        all_ranks(lambda: load_native(model, Path(parent["path"]), parent["sha256"], cfg))
        reference = coordinated(rank, lambda: ledger.get("baseline"))
        if reference is None:
            def measure_reference():
                begin = time.monotonic()
                tokenizer = Tokenizer.from_file(str(data.root / "tokenizer.json"))
                console.set_progress("Evaluating the parent on public and historical generation panels")
                evaluation = evaluate(model, tokenizer, controls, device, cfg, min(deadline, begin+16*60))
                return {"base": formal["base"], "parent_retention": formal["gate"],
                        "parent": evaluation, "evaluation_seconds": time.monotonic()-begin}
            reference = coordinated(rank, measure_reference)
            coordinated(rank, lambda: ledger.set("baseline", reference))
        if rank == 0:
            console.set_progress("Checking CUDA reference parity and synchronized AMP skip")
        local_parity = all_ranks(lambda: compare(cfg, rank, device, precision))
        # all_ranks returns the local value; explicitly gather rank receipts.
        parity = all_gather_object(local_parity)
        if len(parity) != world or not all(
                isinstance(x, dict) and x.get("injected_overflow_passed") is True
                and x.get("uses_training_exposures") is False for x in parity):
            raise RuntimeError("CUDA AMP synchronization was not established")
        model.train()
        model = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)
        optimizer = torch.optim.AdamW(split_weight_decay(model), lr=cfg["sft_peak_lr"],
                                      betas=(.9, .95), eps=1e-8)
        scaler = torch.amp.GradScaler("cuda", enabled=True, init_scale=1024)
        rows = phases["startup"]
        torch.cuda.reset_peak_memory_stats(device)
        outcomes = previous[:]
        for idx, item in enumerate(rows[len(previous):], start=len(previous)):
            charge = _receipt(data, [item], cfg["replay_context"])
            charge["allocation_sha256"] = digest(asdict(item))
            coordinated(rank, lambda: ledger.reserve("startup", idx, charge))
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            begin = time.monotonic()
            counts, metrics = backward_update(model, local_steps(data, item, cfg, rank),
                                               {"sft": .60, "replay": .40}, scaler, device,
                                               precision, len(CAPS), world)
            expected = charge["streams"]
            if (counts["sft"] != expected["answer"] + expected["eos"]
                    or counts["replay"] != sum(charge["replay"].values())):
                raise ValueError("CUDA startup global answer/EOS or replay denominator differs")
            if not all(math.isfinite(value) for pair in metrics.values() for value in pair):
                raise FloatingPointError("Non-finite startup CUDA loss")
            skipped, norm = optimizer_step(model, optimizer, scaler, device, 1.0)
            torch.cuda.synchronize(device)
            elapsed = max(all_gather_object(time.monotonic() - begin))
            if skipped or norm is None or not math.isfinite(norm) or norm <= 0:
                coordinated(rank, lambda: ledger.complete("startup", idx, True))
                raise FloatingPointError("CUDA startup optimizer was skipped or had a zero/non-finite update")
            current = weights_digest(model.module.state_dict())
            if len(set(all_gather_object(current))) != 1 or current == parent["weights_sha256"]:
                raise ValueError("CUDA DDP ranks did not apply the same nonzero update")
            devices = all_gather_object({"peak_allocated": torch.cuda.max_memory_allocated(device),
                                         "peak_reserved": torch.cuda.max_memory_reserved(device),
                                         "free_after": torch.cuda.mem_get_info(device)[0]})
            record = {"global_targets": counts, "gradient_norm": norm, "seconds": elapsed, "memory": devices,
                      "longest_sequence": max(int(data.sft.lengths[i]) for i in item.examples)}
            coordinated(rank, lambda: ledger.complete("startup", idx, False, diagnostic=record))
            outcomes.append(record)
            if rank == 0:
                console.set_progress(f"Completed diagnostic {idx+1}/{len(rows)}")
                console.line(f"Startup diagnostic {idx+1}/{len(rows)} | {elapsed:.2f}s | {counts}")
        representative = [row["seconds"] for row in outcomes[1:]]
        update_seconds = max(max(representative), statistics.median(representative)*1.2)
        planned = len(phases["sft"])
        checkpoints = {cfg["safety_updates"], planned} | set(range(cfg["retention_updates"], planned, cfg["retention_updates"]))
        generation_checks = sum(x in {planned, cfg["safety_updates"]} or x % cfg["health_updates"] == 0
                                for x in checkpoints)
        eval_seconds = max(cfg["runtime_evaluation_reserve_minutes"]*60,
                           reference["evaluation_seconds"]*generation_checks*1.25 + formal["seconds"]*len(checkpoints)/2*1.25
                           + cfg["export_reserve_minutes"]*60)
        estimate = update_seconds*planned + eval_seconds
        result = {"passed": estimate <= deadline-time.monotonic(), "plan_sha256": identity["plan"],
                  "configuration_sha256": identity["configuration"], "corpus_sha256": identity["corpus"],
                  "parent_sha256": identity["parent"], "controls_sha256": identity["controls"],
                  "device_profile": profile, "torch": str(torch.__version__), "precision": str(precision),
                  "measured_updates": outcomes, "parity": parity, "formal_retention": formal["gate"],
                  "estimate_seconds": estimate, "conservative_update_seconds": update_seconds,
                  "parent_evaluation_seconds": reference["evaluation_seconds"],
                  "remaining_evaluation_and_export_seconds": eval_seconds,
                  "exposure": coordinated(rank, lambda: ledger.totals().get("startup", {}))}
        if not result["passed"]:
            coordinated(rank, lambda: atomic_json(output / "cuda_startup.json", result))
            raise RuntimeError("CUDA-measured training and evaluation reserve exceed the configured budget")
        coordinated(rank, lambda: ledger.set("startup_passed", result))
        coordinated(rank, lambda: ledger.require_startup_success(rows))
        coordinated(rank, lambda: atomic_json(output / "cuda_startup.json", result))
        return result
    finally:
        heartbeat.close()
        if ledger is not None:
            ledger.db.close()
        if lock is not None:
            lock.close()
        cleanup()
