"""Command line for planning, supervised training, and frozen-panel evaluation."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from lifelm_v02_week_3.inference.load_model import file_sha256, load_assets
from lifelm_v02_week_3.transformer import LifeLMGPT

from .checkpoint import checkpoint_state, load_resume, plan_digest, save_checkpoint
from .data import (PILOT, PREPARATION_SHA256, ROOT, Example, Update, load_dataset, load_tokenizer,
                   measure_plan, preparation, update_plan)
from .evaluation import generate_development, measure_retention, score_gate
from .trainer import Progress, Settings, build_optimizer, configure_runtime, environment, evaluate_loss, train_update, warmup_steps


def emit(record, stream=None):
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=stream, flush=True)


def write_report(path, report):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def settings_for(args):
    return Settings(**{name: getattr(args, name) for name in Settings.__dataclass_fields__
                       if hasattr(args, name)})


def load_inputs(args, frozen, tokenizer, settings):
    train, validation, identity = load_dataset(args.dataset_dir, args.dataset_manifest_sha256, frozen, tokenizer)
    plan = update_plan(train, settings.epochs, settings.microbatch_size, settings.gradient_accumulation,
                       settings.seed, settings.shard_count)
    budget = measure_plan(train, plan)
    budget["warmup_successful_updates"] = warmup_steps(len(plan), settings)
    budget["learning_rate_clock"] = "successful optimizer updates"
    return train, validation, identity, plan, budget


def verified_base(base, path, device):
    model, _, config, _ = load_assets(
        path or base["path"], ROOT / base["tokenizer"]["path"], device=device,
        expected_checkpoint_hash=base["sha256"], expected_tokenizer_hash=base["tokenizer"]["sha256"],
    )
    if (config != base["config"] or next(model.parameters()).dtype != torch.float32
            or sum(param.numel() for param in model.parameters()) != base["params"]):
        raise ValueError("Verified Base model config, precision or parameter count does not match")
    return model


def run_training(args, frozen, tokenizer):
    if not args.execute:
        raise ValueError("An authorized training run requires --execute")
    settings = settings_for(args)
    device = torch.device(args.device)
    configure_runtime(device, settings, args.threads)
    train, validation, dataset, plan, budget = load_inputs(args, frozen, tokenizer, settings)
    if args.checkpoint_every < 0:
        raise ValueError("Checkpoint interval must be nonnegative")
    stop = args.stop_after_attempt if args.stop_after_attempt is not None else len(plan)
    if not 1 <= stop <= len(plan):
        raise ValueError("Stop attempt must be inside the update plan")
    identity = {
        "base_sha256": frozen["base"]["sha256"], "preparation_sha256": PREPARATION_SHA256,
        "dataset": dataset, "settings": asdict(settings), "environment": environment(device),
        "order_sha256": plan_digest(train, plan), "planned_attempts": len(plan),
    }
    if args.resume:
        model = LifeLMGPT(frozen["base"]["config"]).to(device)
    else:
        model = verified_base(frozen["base"], args.base, device)
    optimizer, scheduler, scaler = build_optimizer(model, settings, len(plan))
    progress = (load_resume(args.resume, model, optimizer, scheduler, scaler, identity, device)
                if args.resume else Progress())
    if stop <= progress.attempted_updates:
        raise ValueError("Nothing to run after the resume cursor")
    args.run_dir.mkdir(exist_ok=False)
    write_report(args.run_dir / "run.json", {"identity": identity, "budget": budget,
                 "resumed_from": str(args.resume) if args.resume else None})
    with (args.run_dir / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for update in plan[progress.attempted_updates:stop]:
            metrics = train_update(model, train, update, optimizer, scheduler, scaler, device, settings, progress)
            attempted = progress.attempted_updates
            emit({"kind": "training", "epoch": update.epoch, "metrics": metrics,
                  "progress": asdict(progress)}, log)
            cadence = args.checkpoint_every and attempted % args.checkpoint_every == 0
            if update.milestone or cadence or attempted == stop:
                name = f"attempt-{attempted:06d}.pt"
                save_checkpoint(args.run_dir / name, model, optimizer, scheduler, scaler,
                                progress, identity, device)
                emit({"kind": "checkpoint", "name": name, "milestone": update.milestone,
                      "attempt": attempted}, log)
                if update.milestone or attempted == stop:
                    result = evaluate_loss(model, validation, device, settings)
                    emit({"kind": "sft_validation", "checkpoint": name, "metrics": result}, log)
    emit({"run_dir": str(args.run_dir), "progress": asdict(progress)})


def run_evaluation(args, frozen, tokenizer):
    if args.out.exists():
        raise FileExistsError(args.out)
    digest = file_sha256(args.checkpoint)
    state = checkpoint_state(args.checkpoint)
    if (state["identity"]["base_sha256"] != frozen["base"]["sha256"]
            or state["identity"]["preparation_sha256"] != PREPARATION_SHA256
            or state["model_config"] != frozen["base"]["config"]):
        raise ValueError("Candidate checkpoint does not descend from the frozen preparation")
    threads = (frozen["panels"]["development"]["settings"]["threads"] if args.kind == "development"
               else 4 if args.kind == "retention" else args.threads)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    model = LifeLMGPT(state["model_config"])
    model.load_state_dict(state["model"], strict=True)
    attempted = state["progress"]["attempted_updates"]
    identity = state["identity"]["dataset"]
    del state
    if args.kind == "development":
        report = generate_development(model, tokenizer, frozen, args.panel or "interim")
    elif args.kind == "retention":
        report = measure_retention(model, frozen, args.panel or "primary")
    else:
        if args.panel is not None:
            raise ValueError("Independent SFT validation has one split")
        _, validation, current = load_dataset(args.dataset_dir, args.dataset_manifest_sha256, frozen, tokenizer)
        if identity != current:
            raise ValueError("Independent validation must match the checkpoint dataset identity")
        report = {"kind": "sft_validation", "metrics": evaluate_loss(model, validation, torch.device("cpu"),
                                                                     Settings())}
    write_report(args.out, {"checkpoint_sha256": digest, "attempted_updates": attempted, **report})


def preflight(args):
    """Exercise the device on a small random-weight model with the native head dimension."""
    settings = settings_for(args)
    device = torch.device(args.device)
    configure_runtime(device, settings, args.threads)
    memory = None
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        torch.cuda.reset_peak_memory_stats(device)
        memory = {"initial_free_bytes": free, "total_bytes": total}
    model = LifeLMGPT({"vocab_size": 64, "d_model": 128, "num_heads": 2,
                       "transformer_blocks": 1, "context_length": 32}).to(device)
    examples = [Example("fixture-a", (1, 2, 3, 4), (-100, -100, 4, 0)),
                Example("fixture-b", (1, 9, 7, 2, 3, 6), (-100, -100, 2, 3, 6, 0))]
    plan = (Update(1, ((0, 1),), None),) * 2
    optimizer, scheduler, scaler = build_optimizer(model, settings, len(plan))
    progress = Progress()
    for update in plan:
        train_update(model, examples, update, optimizer, scheduler, scaler, device, settings, progress)
    if progress.successful_updates == 0:
        raise RuntimeError("Synthetic preflight had no successful optimizer updates")
    if memory is not None:
        torch.cuda.synchronize(device)
        memory.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    emit({"kind": "synthetic_preflight", "environment": environment(device), "settings": asdict(settings),
          "progress": asdict(progress), "cuda_fixture_memory": memory})


def add_dataset_options(parser):
    parser.add_argument("--dataset-dir", type=Path, default=PILOT)
    parser.add_argument("--dataset-manifest-sha256")


def add_schedule_options(parser):
    defaults = Settings()
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--microbatch-size", type=int, default=defaults.microbatch_size)
    parser.add_argument("--gradient-accumulation", type=int, default=defaults.gradient_accumulation)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--warmup-fraction", type=float, default=defaults.warmup_fraction)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--shards", dest="shard_count", type=int)


def add_device_options(parser):
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--sdpa", choices=("auto", "efficient", "math"), default="auto")
    parser.add_argument("--projection", choices=("selected", "dense"), default="selected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="validate the dataset and print exact budgets without updating weights")
    add_dataset_options(plan)
    add_schedule_options(plan)
    train = commands.add_parser("train", help="start or resume an authorized run in a fresh output directory")
    add_dataset_options(train)
    add_schedule_options(train)
    add_device_options(train)
    train.add_argument("--execute", action="store_true")
    train.add_argument("--run-dir", type=Path, required=True)
    source = train.add_mutually_exclusive_group()
    source.add_argument("--base", type=Path, help="relocated copy of the frozen Base checkpoint")
    source.add_argument("--resume", type=Path, help="restore a previous optimizer-boundary checkpoint")
    train.add_argument("--checkpoint-every", type=int, default=0)
    train.add_argument("--stop-after-attempt", type=int, help="absolute attempt number at which to save and pause")
    check = commands.add_parser("preflight", help="small synthetic forward, backward, clipping and optimizer check")
    add_device_options(check)
    evaluation = commands.add_parser("evaluate", help="score a candidate checkpoint using a frozen evaluation")
    add_dataset_options(evaluation)
    evaluation.add_argument("--kind", choices=("sft", "development", "retention"), required=True)
    evaluation.add_argument("--panel", choices=("interim", "full", "primary", "confirmation"))
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--out", type=Path, required=True)
    evaluation.add_argument("--threads", type=int, default=2)
    gate = commands.add_parser("gate", help="apply the Step 1 decision rules to paired reviewed reports")
    for name in ("generation", "retention", "review", "out"):
        gate.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "preflight":
        preflight(args)
        return
    if args.command == "train" and not args.execute:
        parser.error("An authorized training run requires --execute")
    frozen = preparation()
    if args.command == "gate":
        reports = [json.loads(path.read_text()) for path in (args.generation, args.retention, args.review)]
        write_report(args.out, score_gate(frozen, *reports))
        return
    tokenizer = load_tokenizer(frozen["base"])
    if args.command == "plan":
        settings = settings_for(args)
        _, _, identity, _, budget = load_inputs(args, frozen, tokenizer, settings)
        emit({"dataset": identity, "settings": asdict(settings), "budget": budget})
    elif args.command == "train":
        run_training(args, frozen, tokenizer)
    else:
        run_evaluation(args, frozen, tokenizer)


if __name__ == "__main__":
    main()
