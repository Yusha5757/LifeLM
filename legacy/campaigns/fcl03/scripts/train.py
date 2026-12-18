#!/usr/bin/env python3
"""FCL-03-GPU campaign launcher.

Production is deliberately explicit: the script refuses to start a non-smoke
run unless ``--production`` is passed.  CPU runs are allowed only for smoke
testing and are announced loudly, because a 100M-parameter SFT campaign on CPU
is not a valid production configuration.

    torchrun --standalone --nproc_per_node=2 scripts/train.py \
        --config configs/fcl03_config.json --production --session-minutes 660

    python scripts/train.py --config configs/fcl03_config.json --smoke \
        --max-updates 2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import runpy
import signal
import sys
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from fcl03 import dist_utils  # noqa: E402
from fcl03.capacity import audited_mixture_capacity, optimization_minutes  # noqa: E402
from fcl03.config import load_config  # noqa: E402
from fcl03.engine import Trainer, log  # noqa: E402
from fcl03.pack import file_sha256  # noqa: E402
from fcl03.timing import CampaignBudget  # noqa: E402

ORIGINAL_SESSION_MINUTES = 660


def verify_hash_manifest(root, relative):
    seen = set()
    for line in (root / relative).read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = (root / name).resolve()
        if not path.is_relative_to(root) or name in seen or file_sha256(path) != digest:
            raise ValueError(f"Manifest verification failed: {name}")
        seen.add(name)
    if not seen:
        raise ValueError(f"Empty hash manifest: {relative}")
    return len(seen)


def verify_inputs(config, root: Path) -> dict:
    if file_sha256(root / "base.pt") != config.base_sha256:
        raise ValueError("Base checkpoint SHA-256 mismatch")
    if file_sha256(root / "prepared_data/tokenizer.json") != config.tokenizer_sha256:
        raise ValueError("Tokenizer SHA-256 mismatch")
    files = verify_hash_manifest(root, "manifests/asset_sha256.txt")
    code = verify_hash_manifest(root, "manifests/code_sha256.txt")
    return {"base_sha256": config.base_sha256, "tokenizer_sha256": config.tokenizer_sha256,
            "verified_data_files": files, "verified_code_files": code}


def validate_production_request(config, readiness, minutes, seed):
    approval = readiness["intended_campaign"]
    if approval["profile"] != "original_11h" or config["campaign.profile"] != approval["profile"]:
        raise ValueError("Production requires the original 11-hour campaign profile")
    if not (minutes == ORIGINAL_SESSION_MINUTES == approval["total_minutes"]
            == config["campaign.total_budget_minutes"]):
        raise ValueError("The original campaign requires a 660-minute session")
    if not readiness["local_launch_blockers_cleared"]:
        raise ValueError("Release has unresolved local launch blockers. Read FCL03_TEST_RESULTS.md.")
    if seed != approval["audited_seed"]:
        raise ValueError("Production requires the audited sampler seed")
    if optimization_minutes(config, CampaignBudget(minutes).train_stop) <= 0:
        raise ValueError("Session is too short for startup, monitoring, and final evaluation")


def require_dual_t4(torch, world_size, local_world_size):
    if world_size != 2 or local_world_size != 2 or not torch.cuda.is_available() or torch.cuda.device_count() != 2 or any(
            "T4" not in torch.cuda.get_device_name(i) for i in range(2)):
        raise ValueError("Production requires two NVIDIA T4 GPUs and two local torchrun ranks")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/fcl03_config.json")
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--resume", default=None, help="checkpoint path or 'latest'")
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--startup-only", action="store_true",
                        help="Run mandatory dual-T4 Step 0 and write the capacity decision without optimization")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--session-minutes", type=float)
    parser.add_argument("--started-monotonic", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    now = time.monotonic()
    started = args.started_monotonic if args.started_monotonic is not None else now
    if not math.isfinite(started) or started > now:
        parser.error("The session start must be a finite monotonic timestamp at or before now")

    root = Path(args.root).resolve()
    config = load_config(ROOT / args.config)
    if args.session_minutes is None:
        args.session_minutes = config["campaign.total_budget_minutes"]
    if not args.smoke and not args.production:
        print("Refusing to start: pass --production for the original 11-hour campaign, "
              "or --smoke for a bounded CPU/GPU check.", file=sys.stderr)
        return 2
    if args.production and args.smoke:
        print("--production and --smoke are mutually exclusive", file=sys.stderr)
        return 2
    if args.startup_only and (not args.production or args.resume):
        parser.error("--startup-only requires a fresh --production invocation")
    if not 0 < args.session_minutes <= config["campaign.total_budget_minutes"]:
        parser.error(f"Session duration must be positive and within {config['campaign.total_budget_minutes']} minutes")
    if args.smoke and (args.max_updates is None or not 1 <= args.max_updates <= 2):
        parser.error("bounded smoke requires --max-updates 1 or 2")
    if args.production:
        if args.max_updates is not None:
            parser.error("Production uses the calibrated attempt budget; --max-updates is smoke-only")
        if config.path.resolve() != root / "configs/fcl03_config.json":
            parser.error("Production requires the packaged configuration")
        readiness = json.loads((root / "manifests/release_status.json").read_text())
        try:
            validate_production_request(config, readiness, args.session_minutes, args.seed)
        except ValueError as exc:
            parser.error(str(exc))
        if now - started >= args.session_minutes * 60:
            parser.error("The authorized session has already expired")
    import torch
    if args.production:
        try:
            require_dual_t4(torch, dist_utils.env_world_size(), int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
        except ValueError as exc:
            parser.error(str(exc))
        storage = (args.output_dir or root).resolve()
        if not storage.exists():
            storage = storage.parent
        if shutil.disk_usage(storage).free < 15_000_000_000:
            raise SystemExit("Kaggle execution requires 15 GB free")

    torch.manual_seed(args.seed)
    hashes = verify_inputs(config, root)
    log(f"verified inputs: {json.dumps(hashes)}")
    if args.production:
        receipt = json.loads((root / "manifests/training_capacity.json").read_text())
        pack_hash = file_sha256(root / "prepared_data/release/sft_train.manifest.json")
        for context in config["context.training_context_candidates"]:
            attempts = audited_mixture_capacity(receipt, config, seed=args.seed,
                                                train_manifest_sha256=pack_hash, context=context)
            if attempts != readiness["verified_permitted_sft_attempts"][str(context)]:
                parser.error(f"Capacity receipt disagrees with the approved context {context} limit")
    if not torch.cuda.is_available():
        log("CPU smoke mode: CUDA unavailable; results are a functional check only")

    resume = None
    if args.resume:
        if args.resume == "latest":
            directory = args.output_dir or root / "runs"
            pointers = sorted(directory.glob("**/recovery_rolling/latest.json"),
                              key=lambda p: p.stat().st_mtime_ns)
            if not pointers:
                raise SystemExit("No rolling recovery receipt found")
            pointer = pointers[-1]
            metadata = json.loads(pointer.read_text())
            resume = (pointer.parent / metadata["file"]).resolve()
            if (resume.parent != pointer.parent.resolve() or
                    file_sha256(resume) != metadata["sha256"]):
                raise ValueError("Latest recovery receipt failed its SHA-256 check")
        else:
            resume = Path(args.resume)
        log(f"resume from {resume}")

    try:
        if args.production:
            remaining = args.session_minutes * 60 - (time.monotonic() - started)
            if remaining <= 0:
                raise SystemExit("The authorized session has already expired")
            startup_left = config["campaign.startup_minutes"] * 60 - (time.monotonic() - started)
            if startup_left <= 0:
                raise SystemExit("The Step-0 startup window has already expired")
            signal.setitimer(signal.ITIMER_REAL, min(180, startup_left, remaining))
            # Rank zero can spend the full strategic-evaluation budget before
            # broadcasting. Allow that wait, but bound a stalled collective.
            _, rank, _, device = dist_utils.init_distributed(backend="nccl", timeout_minutes=8)
            parity = runpy.run_path(str(root / "tests/test_ddp_parity.py"))["cuda_startup_parity"]
            parity(rank, device)
            dist_utils.barrier()
            remaining = args.session_minutes * 60 - (time.monotonic() - started)
            if resume is None:
                remaining = min(remaining, config["campaign.startup_minutes"] * 60 - (time.monotonic() - started))
            signal.setitimer(signal.ITIMER_REAL, max(0.001, remaining))
        trainer = Trainer(config, root, resume=resume, max_updates=args.max_updates,
                          smoke=args.smoke, session_minutes=args.session_minutes,
                          output_dir=args.output_dir, seed=args.seed, started=started)
        if args.production:
            remaining = 60 * (args.session_minutes - trainer.minute())
            if remaining <= 0:
                raise SystemExit("The authorized session has already expired")
            signal.setitimer(signal.ITIMER_REAL, remaining)
        if args.production and (args.startup_only or not trainer.startup_capacity["passed"]):
            summary = {"production_optimization_started": False,
                       "startup_only": args.startup_only,
                       "capacity_receipt": str(trainer.run_dir / "reports/startup_capacity.json"),
                       "gate_c_passed": trainer.startup_capacity["passed"]}
        else:
            summary = trainer.run()
    finally:
        dist_utils.cleanup()
        if args.production:
            signal.setitimer(signal.ITIMER_REAL, 0)
    if summary:
        print(json.dumps(summary, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
