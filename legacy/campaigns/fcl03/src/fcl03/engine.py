"""FCL-03 training engine: DDP, global-normalized objectives, controller.

Design invariants (each is enforced here, not left to convention):

* One optimizer update consumes one *global* SFT batch of
  ``sft_global_batch_sequences`` sequences plus a fixed number of replay (and,
  in fallback, prose) windows.
* Rank 0 selects every global index once per update and broadcasts the list;
  ranks slice disjoint shares.  Exposure counters therefore advance identically.
* Before any accumulation step, the per-stream *global* valid-target counts are
  produced by an all-reduce of local counts.
* Each rank's local loss is ``world_size * (w * local_sum / global_count)``.
  DDP averages gradients over ranks, cancelling the ``world_size`` factor, so
  the resulting gradient is exactly the globally normalized objective.
* Non-final accumulation microbatches run under ``no_sync()``; the final one
  synchronizes.
* AMP skips are agreed by all ranks before any optimizer state changes.
* Learning-rate progress uses completed optimizer updates.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from . import dist_utils
from .capacity import audited_mixture_capacity, capped_primary_capacity, CAPPED_PROGRESS_POLICY
from .checkpointing import (CheckpointBudgetError, CheckpointManager, atomic_json, atomic_write, file_sha256,
                            load_checkpoint, restore_training_state, starting_weights, weights_digest)
from .controller import Controller, ControllerConfig
from .evaluation import (
    answer_ce, evaluate_closed_loop, evaluate_deterministic, evaluate_forced_prefix,
    evaluate_generation, retention_ce, retention_drift,
)
from .historical import (answer_ce_historical, crossed_choices, formal_pass, generate_behavioral,
                         generate_screening)
from .timing import CampaignBudget, TIER_B_MINUTES, TIER_C_MINUTES
from .modeling import build_model, parameter_count, split_weight_decay
from .objectives import (
    CoordinatedOutOfMemory, backward_update, build_sft_plan, metrics_to_floats, optimizer_step,
)
from .pack import Pack
from .runtime_data import (
    ExhaustedError, ProseCorpus, SftSampler, WindowSampler, load_retention,
)
from .visibility import CampaignConsole

EARLY_RETENTION_ATTEMPTS = (50, 100, 200, 400)
PROGRESS_INTERVAL = 25


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


STREAM_COUNTERS = ("answer_content", "first_token", "eos", "replay_math", "replay_ml",
                   "replay_english", "prose")


class UpdateScheduler:
    """Linear warmup and cosine tail indexed by completed updates."""

    def __init__(self, config, nominal_updates):
        self.peak = float(config["optimizer.peak_lr"])
        self.floor = float(config["optimizer.floor_lr"])
        self.fraction = float(config["optimizer.warmup_fraction"])
        self.cap = int(config["optimizer.warmup_cap_updates"])
        self.nominal_updates = int(nominal_updates)

    def lr(self, completed: int, multiplier: float = 1.0) -> float:
        warmup = min(self.cap, max(1, int(self.nominal_updates * self.fraction)))
        index = completed + 1
        if index <= warmup:
            return multiplier * self.peak * index / warmup
        fraction = min(1.0, (index - warmup) / max(1, self.nominal_updates - warmup))
        return multiplier * (self.floor + 0.5 * (self.peak - self.floor)
                             * (1.0 + math.cos(math.pi * fraction)))

    def state(self, completed: int) -> dict:
        return {"kind": "update_cosine", "completed": completed,
                "nominal_updates": self.nominal_updates}


def fresh_ledgers():
    return {key: dict.fromkeys(STREAM_COUNTERS, 0) for key in
            ("applied", "spent_total", "skipped", "discarded_rollback")}


def record_exposure(ledgers, counts, skipped):
    for key, count in counts.items():
        ledgers["spent_total"][key] += count
        ledgers["skipped" if skipped else "applied"][key] += count


def discard_exposure(ledgers, saved):
    for key in STREAM_COUNTERS:
        prior = saved["applied"][key]
        ledgers["discarded_rollback"][key] += ledgers["applied"][key] - prior
        ledgers["applied"][key] = prior


@dataclass
class UpdateStats:
    update: int
    minute: float
    sft_sequences: int
    sft_valid_content: int
    sft_valid_eos: int
    replay_windows: int
    prose_windows: int
    global_sft_targets: int
    global_replay_targets: int
    global_prose_targets: int
    sft_sum: float
    replay_sum: float
    prose_sum: float
    lr: float
    grad_norm: float | None
    skipped_amp: bool
    step_seconds: float
    coefficients: dict
    input_tokens: int
    oom_backoff: bool = False


class Trainer:
    def __init__(self, config, root: Path, *, resume: Path | None = None,
                 max_updates: int | None = None, smoke: bool = False,
                 session_minutes=None, output_dir=None, seed=20261212, started=None):
        self.config = config
        self.root = Path(root)
        self.smoke = smoke
        self.max_updates = max_updates
        self.started = started if started is not None else time.monotonic()
        self.session_minutes = min(float(config["campaign.total_budget_minutes"]),
                                   float(session_minutes or config["campaign.total_budget_minutes"]))
        self.budget = CampaignBudget(self.session_minutes)
        self.hard_stop = self.budget.train_stop
        if not smoke and self.hard_stop <= config["campaign.startup_minutes"]:
            raise ValueError("Insufficient session time for startup and protected final evaluation")
        self.seed = seed
        self.eval_overhead = 0.0
        self.throughput = None
        self.training_continuation = []
        self.safe_generation = None
        self.candidate_metrics = {}

        world = int(config["distributed.world_size"])
        use_dist, rank, world_actual, device = dist_utils.init_distributed()
        if not use_dist:
            rank, world_actual = 0, 1
        self.use_dist = use_dist
        self.rank = rank
        self.world = world_actual
        self.device = device
        if not dist_utils.is_rank0():
            rank = dist_utils.env_rank()
            self.rank = rank
        self.is_main = (dist_utils.env_rank() == 0) if use_dist else True
        if self.world != world and not smoke:
            raise RuntimeError(f"WORLD_SIZE {self.world} != configured {world}")

        rank_seed = seed + self.rank
        random.seed(rank_seed)
        np.random.seed(rank_seed % (2**32))
        torch.manual_seed(rank_seed)
        if resume is not None:
            previous_run = Path(resume).resolve().parents[1]
            self.run_dir = previous_run
        else:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            requested = Path(output_dir) if output_dir else self.root / "runs" / stamp
            self.run_dir = Path(dist_utils.broadcast_object(str(requested) if self.is_main else None))
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "logs/train_metrics.jsonl"
        self.eval_path = self.run_dir / "logs/evaluations.jsonl"
        (self.run_dir / "reports").mkdir(exist_ok=True)
        (self.run_dir / "raw_generations").mkdir(exist_ok=True)
        self.log(f"run directory {self.run_dir} device={device} world={self.world} smoke={smoke}")

        self.amp_enabled = device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

        self.pack = Pack(self.root / "prepared_data/release", "sft_train")
        capabilities = self.pack.capabilities
        self.n_capabilities = len(capabilities)
        model_config = dict(config.model_config)
        self.model = build_model(model_config, training=True)
        base_path = self.root / "base.pt"
        self._load_base(base_path)
        self.model.to(device)
        self._wrap_model(self.model)
        self.parameter_count = parameter_count(self.model.module if hasattr(self.model, "module") else self.model)
        self.log(f"model parameters {self.parameter_count:,}")

        groups = split_weight_decay(self.model)
        self.optimizer = torch.optim.AdamW(
            groups,
            lr=float(config["optimizer.peak_lr"]),
            betas=tuple(config["optimizer.betas"]),
            eps=float(config["optimizer.eps"]),
        )
        self.scheduler = UpdateScheduler(config, 7_190)
        self.planned_data_attempts = None
        self.startup_capacity = None
        self.microbatch = 1 if smoke else int(config["distributed.sft_microbatch_per_gpu"])
        self.context_length = 128 if smoke else int(config["context.default_training_context"])
        self.sft_batch = 2 * self.world if smoke else int(config["distributed.sft_global_batch_sequences"])
        self.replay_count = (self.world * len(config["data.replay_domains"]) if smoke
                             else int(config["distributed.replay_windows_global"]))
        self.sampler = SftSampler(self.pack, config, seed=self.seed + 311,
                                  max_length=self.context_length)
        replay_dir = self.root / self.config["paths.replay_dir"]
        if not replay_dir.exists():
            replay_dir = self.root / "prepared_data/replay"
        self.replay = WindowSampler(
            {domain: replay_dir / f"{domain}.train.bin" for domain in config["data.replay_domains"]},
            window_targets=32 if smoke else int(config["distributed.replay_window_targets"]),
            segments=32,
            seed=self.seed + 911,
            cap_epochs=float(config["data.replay_reuse_cap_epochs"]),
        )
        prose_path = self.root / "prepared_data/prose/prose_train.bin"
        self.prose = ProseCorpus(prose_path, seed=self.seed + 733,
                                 cap_epochs=float(config["data.prose_reuse_cap_epochs"])) \
            if prose_path.exists() else None
        self.retention = {
            domain: (windows, np.memmap(self.root / "evaluation/retention" /
                                       f"fast_extra.{domain}.bin", dtype="<u2", mode="r")[None, :])
            for domain, windows in load_retention(replay_dir, list(config["data.replay_domains"])).items()
        }
        self._base_retention_cache = None
        self._base_continuation = None
        self.base_formal = {}
        self.base_validation = {}
        self.formal_retention = {}
        for panel in ("primary", "confirmation"):
            self.formal_retention[panel] = {
                domain: np.memmap(self.root / "evaluation/retention" / f"{panel}.{domain}.bin",
                                  dtype="<u2", mode="r").reshape(32, 513)
                for domain in config["data.replay_domains"]}
        self.validation = Pack(self.root / "prepared_data/release", "sft_validation")
        self.panels = self.root / "evaluation/panels"
        with (self.panels / "heldout_dev.jsonl").open() as stream:
            self.validation_indices = [int(json.loads(line)["id"].removeprefix("val_"))
                                       for line in stream]
        self.historical = self.root / "evaluation/historical"
        self._amp_streak = 0

        control = ControllerConfig.from_config(config)
        control.training_deadline_minute = self.hard_stop
        control.hard_deadline_minute = self.session_minutes
        self.controller = Controller(control)
        identity = {
            "campaign": config.raw["campaign_id"], "config": config.raw, "seed": seed,
            "session_minutes": self.session_minutes, "smoke": self.smoke,
            "data_sha256": file_sha256(self.root / "manifests/asset_sha256.txt"),
            "code_sha256": file_sha256(self.root / "manifests/code_sha256.txt"),
            "torch": str(torch.__version__), "python": list(sys.version_info[:3]),
            "numpy": np.__version__, "world_size": self.world,
            "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        }
        self.checkpoint = CheckpointManager(
            self.run_dir, self.model, self.optimizer, None, self.scaler,
            identity=identity, rank=self.rank, world=self.world, device=device,
            base_sha256=config.base_sha256,
        )
        self.progress = {
            "update": 0, "attempted": 0, "successful": 0, "skipped": 0,
            "sft_sequences": 0, "sft_tokens": 0, "replay_tokens": 0, "prose_tokens": 0,
            "ledgers": fresh_ledgers(),
        }
        self.tier_b = config["campaign.tier_b_times_minutes"]
        self.tier_c = config["campaign.tier_c_times_minutes"]
        self.evaluated_b: set[int] = set()
        self.evaluated_c: set[int] = set()
        self.evaluated_early_retention: set[int] = set()
        with self._console_session():
            if resume is not None:
                self.resume(resume)
            elif not self.smoke:
                with self._phase("Step 0 throughput calibration"):
                    measurements = self.calibrate()
                with self._phase("fresh Base evaluations"):
                    self.baseline()
                if self.assess_startup_capacity(measurements)["passed"]:
                    self._initialize_base_recovery()
        self.log(f"training context {self.context_length}")

    # -- setup -------------------------------------------------------------
    def log(self, message: str) -> None:
        if self.is_main:
            log(message)

    def _console_session(self):
        if not self.is_main or self.smoke:
            return nullcontext()
        self._console = CampaignConsole(self.log)
        return self._console.active()

    def _phase(self, label):
        console = getattr(self, "_console", None)
        return console.phase(label) if console is not None else nullcontext()

    def _line(self, message):
        console = getattr(self, "_console", None)
        if console is not None:
            console.line(message)
        else:
            self.log(message)

    def _record_console_progress(self, stats=None, *, resumed=False):
        console = getattr(self, "_console", None)
        if console is None:
            return
        p = self.progress
        planned = self.planned_data_attempts
        summary = (f"attempted={p['attempted']:,}/{planned if planned is not None else 'unplanned'} "
                   f"successful={p['successful']:,} skipped={p['skipped']:,}")
        console.set_progress(summary)
        if stats is None or (not resumed and p["attempted"] % PROGRESS_INTERVAL):
            return
        ledgers = p["ledgers"]
        measurement = (self.startup_capacity or {}).get("calibration", {})
        calibration = measurement.get(self.context_length) or measurement.get(str(self.context_length), {})
        seconds_per_update = calibration.get("seconds_per_update")
        remaining = (f"{max(0, planned - p['attempted']) * seconds_per_update / 60:.1f}m"
                     if planned is not None and seconds_per_update is not None else "n/a")
        coeff = "/".join(f"{stats.coefficients[key]:.2f}" for key in ("sft", "replay", "prose"))
        losses = []
        for name in ("sft", "replay", "prose"):
            count = getattr(stats, f"global_{name}_targets")
            value = f"{getattr(stats, name + '_sum') / count:.4f}" if count and not stats.oom_backoff else "n/a"
            losses.append(f"{name}={value}")
        rate = f"{self.throughput:.0f}" if self.throughput is not None else "n/a"
        prefix = ("First successful optimizer update after rollback"
                  if resumed else "Training progress")
        latest_rate = f"{stats.input_tokens / stats.step_seconds:.0f}" if stats.step_seconds > 0 else "n/a"
        self._line(f"{prefix} | {summary} result={'skipped' if stats.skipped_amp else 'applied'} "
                   f"answer_applied={ledgers['applied']['answer_content']:,} "
                   f"answer_consumed={ledgers['spent_total']['answer_content']:,} lr={stats.lr:.3g} "
                   f"sft/replay/prose={coeff} last_loss[{' '.join(losses)}] elapsed={self.minute():.2f}m "
                   f"Step0_input_tok/s={rate} last_attempt_input_tok/s={latest_rate} "
                   f"estimated_optimization_remaining={remaining} "
                   f"wall_to_train_stop={max(0, self.hard_stop - self.minute()):.1f}m")

    def _wrap_model(self, module):
        if self.use_dist and self.device.type == "cuda":
            self.model = DDP(module, device_ids=[self.device.index], output_device=self.device.index,
                             find_unused_parameters=False, gradient_as_bucket_view=True)
        elif self.use_dist:
            self.model = DDP(module, find_unused_parameters=False)
        else:
            self.model = module

    def _load_base(self, path: Path) -> None:
        module = self.model.module if hasattr(self.model, "module") else self.model
        weights = starting_weights(path, self.config.base_sha256, self.config.model_config)
        self._base_weights_sha256 = weights_digest(weights)
        module.load_state_dict(weights, strict=True)

    def calibrate(self):
        from .checkpointing import calibration_snapshot, restore_calibration

        snapshot = calibration_snapshot(self)
        results = {}
        try:
            for context in self.config["context.training_context_candidates"]:
                restore_calibration(self, snapshot)
                self.context_length = context
                torch.cuda.reset_peak_memory_stats(self.device)
                self.sampler = SftSampler(self.pack, self.config, seed=self.seed + 311,
                                          max_length=context)
                trials = []
                while len(trials) < self.config["context.calibration_updates"]:
                    if self._clock() >= self.config["campaign.startup_minutes"]:
                        raise TimeoutError("Calibration exceeded the Step-0 deadline")
                    trial = self.train_update(self.progress["attempted"], log_update=False)
                    if self._amp_streak >= int(self.config["controller.amp.max_consecutive_skips"]):
                        raise RuntimeError(f"Calibration hit the AMP skip limit at context {context}")
                    if trial.oom_backoff:
                        # Only compare samples measured at the effective geometry.
                        trials.clear()
                    else:
                        trials.append(trial)
                if not any(not trial.skipped_amp for trial in trials):
                    raise RuntimeError(f"Calibration made no finite updates at context {context}")
                free, total = torch.cuda.mem_get_info(self.device)
                stats = dist_utils.all_gather_object({
                    "rank": self.rank, "elapsed_seconds": sum(x.step_seconds for x in trials),
                    "free_bytes": free, "total_bytes": total,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
                })
                if not all(0 < m["peak_allocated_bytes"] <= m["peak_reserved_bytes"] <= m["total_bytes"]
                           and 0 < m["free_bytes"] <= m["total_bytes"] for m in stats):
                    raise RuntimeError(f"Calibration failed CUDA memory verification at context {context}")
                elapsed = max(m["elapsed_seconds"] for m in stats)
                results[context] = {
                    "targets_per_second": sum(x.global_sft_targets + x.global_replay_targets for x in trials) / elapsed,
                    "input_tokens_per_second": sum(x.input_tokens for x in trials) / elapsed,
                    "seconds_per_update": elapsed / len(trials),
                    "microbatch_per_rank": self.microbatch,
                    "gpu_memory_by_rank": stats,
                }
        finally:
            restore_calibration(self, snapshot)
        a, b = self.config["context.training_context_candidates"]
        self.context_length = b if results[b]["targets_per_second"] >= 0.85 * results[a]["targets_per_second"] else a
        self.microbatch = results[self.context_length]["microbatch_per_rank"]
        self.sampler = SftSampler(self.pack, self.config, seed=self.seed + 311,
                                  max_length=self.context_length)
        self.throughput = results[self.context_length]["input_tokens_per_second"]
        return results

    def assess_startup_capacity(self, measurements):
        def decide():
            receipt = json.loads((self.root / "manifests/training_capacity.json").read_text())
            audited_mixture_capacity(
                receipt, self.config, seed=self.seed, context=self.context_length,
                train_manifest_sha256=file_sha256(self.pack.directory / "sft_train.manifest.json"))
            elapsed = self.minute()
            result = capped_primary_capacity(
                self.config, receipt["contexts"][str(self.context_length)], self.replay.unique,
                measurements[self.context_length], elapsed_minutes=elapsed, train_stop=self.hard_stop)
            hardware_passed = elapsed <= self.config["campaign.startup_minutes"]
            result.update(kind="startup_capacity", gate_b_passed=hardware_passed,
                          calibration=measurements, session_minutes=self.session_minutes,
                          training_stop_minute=self.hard_stop, final_evaluation_stop_minute=self.budget.final_stop,
                          retention_monitor_minutes=self.tier_b, strategic_generation_minutes=self.tier_c)
            result["passed"] = result["passed"] and hardware_passed
            path = self.run_dir / "reports/startup_capacity.json"
            atomic_json(path, result)
            append_jsonl(self.eval_path, result)
            self.log(f"Gate C {'passed' if result['passed'] else 'blocked'}; receipt: {path}")
            return result

        self.startup_capacity = self._main_result(decide)
        if self.startup_capacity["passed"]:
            self.scheduler.nominal_updates = self.startup_capacity["nominal_scheduler_updates"]
            self.planned_data_attempts = self.startup_capacity["planned_attempts"]
            self.log(f"Capped progress plan: {self.planned_data_attempts} attempts; "
                     f"milestones {self.startup_capacity['milestone_attempts']}")
        return self.startup_capacity

    def _progress_milestones(self):
        receipt = getattr(self, "startup_capacity", None) or {}
        if receipt.get("schedule_policy") == CAPPED_PROGRESS_POLICY:
            return receipt["milestone_attempts"]
        return None

    def _milestone_due(self, label, minute):
        milestones = self._progress_milestones()
        return (self.progress["attempted"] >= milestones[str(label)]
                if milestones is not None else minute >= label)

    def minute(self) -> float:
        return (time.monotonic() - self.started) / 60.0

    # -- data selection ----------------------------------------------------
    def _select_update(self, update_index: int):
        world = self.world
        global_batch = self.sft_batch
        if self.is_main:
            replay_state = self.replay.state()
            prose_state = self.prose.state() if self.prose is not None else None
            try:
                replay_windows = self.replay.choose(self.replay_count)
                prose_starts = []
                prose_exhausted = False
                if self.controller.coefficients["prose"] > 0 and self.prose is not None:
                    try:
                        prose_starts = self.prose.choose(
                            int(self.config["distributed.prose_windows_global"]),
                            int(self.config["distributed.prose_window_targets"]))
                    except ExhaustedError:
                        prose_exhausted = True
                sft_indices = self.sampler.select_update(global_batch, update_index,
                                                        require_complete=True, elapsed_minutes=self.minute())
                self.sampler.commit(sft_indices)
                self.replay.commit(replay_windows)
                if prose_starts:
                    self.prose.commit(len(prose_starts), int(self.config["distributed.prose_window_targets"]))
                payload = {"sft": sft_indices, "replay": replay_windows, "prose": prose_starts,
                           "prose_exhausted": prose_exhausted, "error": None}
            except ExhaustedError as exc:
                self.replay.load_state(replay_state)
                if prose_state is not None:
                    self.prose.load_state(prose_state)
                payload = {"error": str(exc)}
        else:
            payload = None
        payload = dist_utils.broadcast_object(payload, src=0)
        if payload.get("error"):
            raise ExhaustedError(payload["error"])
        if payload["prose_exhausted"]:
            self.controller.end_prose(self.minute(), "prose reuse cap reached")
        per_rank = global_batch // world
        bucket = list(payload["sft"])
        bucket.sort(key=lambda i: int(self.pack.lengths[i]))
        mine = bucket[self.rank::world]
        if len(mine) != per_rank:
            raise RuntimeError("SFT rank partition has the wrong shape")
        replay_per_rank = self.replay_count // world
        replay_mine = payload["replay"][self.rank * replay_per_rank:(self.rank + 1) * replay_per_rank]
        prose_mine = []
        prose_global = int(self.config["distributed.prose_windows_global"])
        per_rank_prose = max(1, prose_global // world)
        if payload["prose"]:
            prose_mine = payload["prose"][self.rank * per_rank_prose:(self.rank + 1) * per_rank_prose]
        return mine, replay_mine, prose_mine

    def train_update(self, update_index: int, *, log_update=True) -> UpdateStats:
        start = time.monotonic()
        minute = self.minute()
        indices, replay_windows, prose_starts = self._select_update(update_index)
        coefficients = self.controller.coefficients
        rows = [(self.pack.sequence_and_boundary(i), int(self.pack.capability[i])) for i in indices]
        steps = []
        micro = min(self.microbatch, len(indices))
        for begin in range(0, len(rows), micro):
            local = rows[begin:begin + micro]
            sequences = [ids.tolist() for (ids, _), _ in local]
            boundaries = [boundary for (_, boundary), _ in local]
            caps = [cap for _, cap in local]
            steps.append(("sft", build_sft_plan(sequences, boundaries, caps), ()))

        replay_domains = [domain for domain, _ in replay_windows]
        replay_ids = np.stack([self.replay.get(domain, pos) for domain, pos in replay_windows])
        steps.append(("replay", torch.from_numpy(replay_ids), replay_domains))
        if prose_starts:
            window = int(self.config["distributed.prose_window_targets"])
            prose_ids = np.stack([self.prose.get(pos, window) for pos in prose_starts])
            steps.append(("prose", torch.from_numpy(prose_ids), ()))

        lr = self.scheduler.lr(self.progress["successful"], self.controller.lr_multiplier)
        previous_lrs = [group["lr"] for group in self.optimizer.param_groups]
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        oom_backoff = False
        fatal_oom = None
        try:
            counts, metrics = backward_update(self.model, steps, coefficients, self.scaler,
                                              self.device, self.amp_enabled, self.n_capabilities,
                                              self.world)
            skipped, grad_norm = optimizer_step(self.model, self.optimizer, self.scaler, self.device,
                                                float(self.config["optimizer.grad_clip"]))
        except CoordinatedOutOfMemory as exc:
            self.optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            # A reserved batch stays charged even when the smallest microbatch fails.
            if self.microbatch <= 4:
                fatal_oom = exc
            else:
                self.microbatch //= 2
                if self.use_dist:
                    module = self.model.module
                    self.model._remove_autograd_hooks()
                    self._wrap_model(module)
                    self.checkpoint.model = self.model
                self.log(f"OOM backoff to {self.microbatch} SFT sequences per microbatch")
            oom_backoff = True
            skipped, grad_norm = True, None
            domain_counts = {d: replay_domains.count(d) * self.replay.window_targets
                             for d in self.config["data.replay_domains"]}
            plan_totals = [batch for stream, batch, _ in steps if stream == "sft"]
            reserved = torch.tensor(
                [sum(batch.valid_content for batch in plan_totals),
                 sum(batch.valid_eos for batch in plan_totals), *domain_counts.values(),
                 sum(batch.numel() - batch.shape[0] for stream, batch, _ in steps if stream == "prose")],
                dtype=torch.int64, device=self.device)
            content, eos, math_count, ml_count, en_count, prose_count = (
                dist_utils.all_reduce_sum(reserved).tolist())
            counts = {"sft": content + eos, "replay": math_count + ml_count + en_count,
                      "prose": prose_count}
            metrics = {key: (0.0, value) for key, value in zip(
                STREAM_COUNTERS, (content, eos, eos, math_count, ml_count, en_count, prose_count))}
            metrics["replay"] = (0.0, counts["replay"])
        if skipped:
            for group, previous in zip(self.optimizer.param_groups, previous_lrs):
                group["lr"] = previous
        exposure = {name: int(metrics.get(name, (0, 0))[1]) for name in STREAM_COUNTERS}
        exposure["first_token"] = int(metrics["first_token"][1])
        record_exposure(self.progress["ledgers"], exposure, skipped)
        self.progress["attempted"] += 1
        if skipped:
            if self.is_main:
                self.sampler.mark_skipped(exposure["answer_content"])
            self.progress["skipped"] += 1
            self._amp_streak += 1
        else:
            if self.is_main:
                self.sampler.mark_successful(exposure["answer_content"])
            self._amp_streak = 0
            self.progress["successful"] += 1
            self.progress["update"] += 1
            applied = self.progress["ledgers"]["applied"]
            self.progress["sft_tokens"] = applied["answer_content"]
            self.progress["replay_tokens"] = sum(applied[f"replay_{d}"] for d in self.config["data.replay_domains"])
            self.progress["prose_tokens"] = applied["prose"]
            self.training_continuation.append(metrics["continuation"])
            self.progress["sft_sequences"] += exposure["eos"]
        input_positions = (
            sum(len(ids) - 1 for (ids, _), _ in rows) +
            replay_ids.shape[0] * (replay_ids.shape[1] - 1) + counts["prose"] // self.world)
        input_positions = int(dist_utils.all_reduce_sum(torch.tensor(
            input_positions, dtype=torch.int64, device=self.device)).item())
        sft_sum = metrics["answer_content"][0] + metrics["eos"][0]
        replay_sum = metrics["replay"][0]
        prose_sum = metrics.get("prose", (0, 0))[0]
        stats = UpdateStats(update_index, minute, exposure["eos"], exposure["answer_content"],
                            exposure["eos"], len(replay_windows) * self.world,
                            len(prose_starts) * self.world, counts["sft"], counts["replay"],
                            counts["prose"], sft_sum, replay_sum, prose_sum, lr, grad_norm,
                            skipped, time.monotonic() - start, coefficients, input_positions, oom_backoff)
        if self.is_main and log_update:
            append_jsonl(self.metrics_path, {
                **vars(stats), "kind": "update",
                "attempted": self.progress["attempted"], "successful": self.progress["successful"],
                "skipped": self.progress["skipped"],
                "realization": self.sampler.realization(),
                "ml_transition": self.sampler.ml_transition,
                "batch_sampling": self.sampler.last_batch,
                "metrics": None if oom_backoff else metrics_to_floats(metrics),
                "ledgers": self.progress["ledgers"],
            })
        if fatal_oom is not None:
            raise fatal_oom
        return stats

    # -- evaluation --------------------------------------------------------
    def _clock(self):
        return dist_utils.broadcast_object(self.minute() if self.is_main else None)

    def _deadline(self, minute):
        return self.started + minute * 60.0

    def _main_result(self, action):
        """Propagate rank-zero failures before any other rank enters a new collective."""
        message = None
        if self.is_main:
            try:
                message = (True, action())
            except Exception as exc:
                message = (False, (type(exc).__name__, str(exc)))
        ok, result = dist_utils.broadcast_object(message)
        if not ok:
            kind, detail = result
            if kind == "TimeoutError":
                raise TimeoutError(detail)
            raise RuntimeError(f"{kind}: {detail}")
        return result

    def _evaluate_continuation(self, *, deadline=None):
        return answer_ce(self.model, self.validation, self.device, self.validation.capabilities,
                         indices=self.validation_indices, deadline=deadline,
                         max_examples=8 if self.smoke else None)

    def _generation_report(self, strategic, deadline):
        path = self.panels
        prefix = "strategic_" if strategic else ""
        tokenizer = self.tokenizer()
        return {
            "generation": evaluate_generation(self.model, tokenizer, path / f"{prefix}generation.jsonl",
                                              self.device, 96, deadline=deadline),
            "forced_prefix": evaluate_forced_prefix(self.model, tokenizer, path / "forced_prefix.jsonl",
                                                    self.device, [0, 1, 4], deadline=deadline),
            "closed_loop": evaluate_closed_loop(self.model, tokenizer, path / f"{prefix}closed_loop.jsonl",
                                                self.device, 64, deadline=deadline),
            "deterministic": evaluate_deterministic(self.model, tokenizer, path / "deterministic.jsonl",
                                                    self.device, 96, deadline=deadline),
        }

    def baseline(self):
        def measure():
            deadline = self._deadline(self.config["campaign.startup_minutes"])
            validation = self._evaluate_continuation(deadline=deadline)
            fast = retention_ce(self.model, self.retention, self.device, deadline)
            formal = {name: retention_ce(self.model, panel, self.device, deadline)
                      for name, panel in self.formal_retention.items()}
            generation = self._generation_report(False, deadline)
            atomic_json(self.run_dir / "raw_generations/base.json", generation)
            atomic_json(self.run_dir / "reports/fresh_base.json",
                        {"fast": fast, "formal": formal, "validation": validation})
            return fast, formal, {"continuation_ce": validation["continuation_ce"]}

        self._base_retention_cache, self.base_formal, self.base_validation = self._main_result(measure)

    def _tier(self, kind, scheduled_minute, start, shared=None, *, early_attempt=None):
        strategic = kind == "tier_c"
        retention_only = kind == "early_retention"
        label = {"tier_b": "Tier B", "tier_c": "Tier C", "early_retention": "Early retention"}[kind]
        label += f" attempt={self.progress['attempted']:,}"
        if scheduled_minute is not None:
            label += f" reference_minute={scheduled_minute}"
        if early_attempt is not None and not retention_only:
            label += f" (includes early retention {early_attempt})"
        deadline = min(self._deadline(start + (TIER_C_MINUTES if strategic else TIER_B_MINUTES)),
                       self._deadline(self.hard_stop))

        def measure():
            metrics = {}
            if not retention_only:
                metrics["answer"] = (shared["answer"] if shared and "answer" in shared
                                     else self._evaluate_continuation(deadline=deadline))
            metrics["retention"] = (shared["retention"] if shared
                                    else retention_ce(self.model, self.retention, self.device, deadline))
            if strategic:
                generation = self._generation_report(True, deadline)
                atomic_json(self.run_dir / f"raw_generations/tier_c_{scheduled_minute}.json", generation)
                metrics.update({
                    "repeat4": generation["generation"]["repeat4"],
                    "premature_eos": generation["generation"]["premature_eos"],
                    "median_answer_tokens": generation["generation"]["median_answer_tokens"],
                    "fail_rate_at_4": generation["forced_prefix"]["4"]["fail_rate"],
                    "det_probe_acc": generation["deterministic"]["accuracy"],
                })
            return metrics

        self._line(f"{label} started")
        with self._phase(label):
            metrics = self._main_result(measure)
        elapsed = self._clock()
        self.eval_overhead += elapsed - start
        report = metrics.get("answer", {})
        drift = retention_drift(metrics["retention"], self._base_retention_cache)
        maximum = max(drift.values())
        health = {"nonterminal_eos": report.get("nonterminal_eos_probability") or 0.0}
        if strategic:
            health.update({key: metrics[key] for key in ("repeat4", "premature_eos")})
        if not retention_only and self.training_continuation:
            train_ce = sum(x[0] for x in self.training_continuation) / max(
                1, sum(x[1] for x in self.training_continuation))
        else:
            train_ce = None
        if kind == "tier_b":
            self.training_continuation.clear()
        reuse_epochs = dist_utils.broadcast_object(
            self.sampler.realization()["effective_epochs"] if self.is_main else None)
        obs = {
            "minute": elapsed, "observed_minute": start, "kind": kind,
            "scheduled_minute": scheduled_minute,
            "attempted": self.progress["attempted"],
            "continuation_ce": report.get("continuation_ce"),
            "continuation_base_ce": self.base_validation["continuation_ce"],
            "train_ce": train_ce, "retention_drift": drift, "retention_ok": maximum <= 0.05,
            "health": health if strategic else None, "health_ok": strategic and (
                metrics["repeat4"] <= 0.22 and metrics["premature_eos"] <= 0.12),
            "safe_checkpoint": self.controller.state["last_safe_checkpoint"],
            "safe_health": self.safe_generation, "reuse_epochs": reuse_epochs,
            "applied_answer_targets": self.progress["ledgers"]["applied"]["answer_content"],
            "prose_available": self.prose is not None and self.prose.unique > 0,
            "forced_prefix": {"fail_rate_at_4": metrics.get("fail_rate_at_4")},
            "remaining_minutes": self.session_minutes - elapsed,
            "amp_consecutive_skips": self._amp_streak,
        }
        if early_attempt is not None:
            self.evaluated_early_retention.add(early_attempt)
            obs["early_retention_attempt"] = early_attempt
        milestones = None if retention_only else self._progress_milestones()
        if milestones is not None:
            obs.update(schedule_policy=CAPPED_PROGRESS_POLICY,
                       reference_minute=scheduled_minute,
                       scheduled_attempt=milestones[str(scheduled_minute)],
                       planned_attempts=self.planned_data_attempts)
        self._main_result(lambda: append_jsonl(self.eval_path, {**obs, "metrics": metrics}))
        actions = self.controller.observe(obs)
        domain_results = " ".join(f"{name}_drift={value:+.6f}" for name, value in drift.items())
        extra = " ".join(f"{key}={metrics[key]:.4f}" for key in (
            "repeat4", "premature_eos", "median_answer_tokens", "fail_rate_at_4", "det_probe_acc")
                         if metrics.get(key) is not None)
        if report.get("continuation_ce") is not None:
            extra = f"continuation_ce={report['continuation_ce']:.4f} {extra}".rstrip()
        decisions = ", ".join(action["type"] + (f" ({action['reason']})" if "reason" in action else "")
                              for action in actions)
        self._line(f"{label} completed in {(elapsed - start) * 60:.1f}s | {domain_results} "
                   f"{extra} decision={decisions}")
        rolled_back = self._apply_actions(actions, obs)
        if rolled_back or self.stop_requested:
            return metrics, True

        # The safe generation receipt and checkpoint must refer to the same weights.
        if (self._checkpoint_boundary() and maximum <= 0.040
                and ((strategic and obs["health_ok"]) or (not strategic and self.safe_generation is None))):
            previous_safe_ce = self.controller.state.get("safe_continuation_ce")
            if early_attempt is not None or previous_safe_ce is None or report["continuation_ce"] <= previous_safe_ce or (
                    strategic and self.safe_generation is None):
                tag = f"early-{early_attempt:08d}" if early_attempt is not None else f"s{scheduled_minute:03d}"
                self._save_safe("trained_generation_safe" if strategic else "trained_retention_only",
                                tag, report.get("continuation_ce"), health if strategic else None)
        if strategic and self._checkpoint_boundary():
            candidate = {"max_drift": maximum, "repeat4": metrics["repeat4"],
                         "median_length": metrics["median_answer_tokens"],
                         "ce_cont": report["continuation_ce"], "minute": elapsed,
                         "update": self.progress["successful"]}
            if eligible_candidate(candidate):
                def export():
                    try:
                        return self._export_checkpoint(f"strategic_{scheduled_minute}", self.progress)
                    except CheckpointBudgetError as exc:
                        self.log(f"milestone skipped for storage: {exc}")
                        return None
                receipt = self._main_result(export)
                if receipt:
                    self.candidate_metrics[receipt["path"]] = candidate
        return metrics, False

    def _apply_actions(self, actions, obs):
        for action in actions:
            kind = action["type"]
            if kind != "noop":
                self._main_result(lambda: append_jsonl(self.run_dir / "logs/controller_events.jsonl",
                                                      {"minute": obs["minute"], "action": action}))
            if kind == "rollback":
                self.rollback(action["checkpoint"])
                self.stop_requested = action.get("stop_after_rollback", False)
                self._awaiting_post_rollback_update = not self.stop_requested
                return True
            if kind in ("stop_training", "export"):
                self.stop_requested = True
            if kind == "fallback" and action.get("reset_optimizer"):
                self.optimizer.state.clear()
                self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
                self.checkpoint.scaler = self.scaler
        return False

    # -- rollback and exact resume ----------------------------------------
    def _checkpoint_boundary(self):
        return self.progress["successful"] > 0 and self._amp_streak == 0

    def _recovery_progress(self):
        return {
            **self.progress, "minute": self.minute(), "context": self.context_length,
            "amp_streak": self._amp_streak, "eval_overhead": self.eval_overhead,
            "evaluated_b": sorted(self.evaluated_b), "evaluated_c": sorted(self.evaluated_c),
            "evaluated_early_retention": sorted(self.evaluated_early_retention),
            "training_continuation": self.training_continuation, "safe_generation": self.safe_generation,
            "candidates": self.candidate_metrics, "microbatch": self.microbatch, "throughput": self.throughput,
            "base_fast": self._base_retention_cache, "base_formal": self.base_formal,
            "base_validation": self.base_validation, "planned_data_attempts": self.planned_data_attempts,
            "startup_capacity": self.startup_capacity,
        }

    def _save(self, kind, tag, *, initial_base=False):
        if not initial_base and not self._checkpoint_boundary():
            raise RuntimeError("Recovery saves require a completed optimizer update")
        self.checkpoint.scheduler_state = self.scheduler.state(self.progress["successful"])
        label = f"Checkpoint save {kind}:{tag} attempt={self.progress['attempted']:,}"
        self._line(f"{label} started")
        with self._phase(label):
            receipt = self.checkpoint.save(kind, tag, self.sampler, self.replay, self.prose,
                                           self.controller, self._recovery_progress(),
                                           expected_weights_sha256=self._base_weights_sha256 if initial_base else None)
        self._line(f"{label} completed | {receipt['path']} sha256={receipt['sha256']}")
        return receipt

    def _export_checkpoint(self, tag, progress, *, final=False):
        label = f"Checkpoint export {tag}"
        self._line(f"{label} started")
        with self._phase(label):
            receipt = self.checkpoint.export(tag, progress, final=final)
        self._line(f"{label} completed | {receipt['path']} sha256={receipt['sha256']}")
        return receipt

    def _save_safe(self, role, tag, continuation_ce=None, health=None, *, initial_base=False):
        state = self.controller.state
        update = {"last_safe_checkpoint": str(self.checkpoint.durable / "safe_best.pt"),
                  "safe_checkpoint_kind": role, "safe_continuation_ce": continuation_ce}
        previous = {key: state.get(key) for key in update}
        previous_health = self.safe_generation
        state.update(update)
        self.safe_generation = health
        try:
            return self._save("durable", tag, initial_base=initial_base)
        except CheckpointBudgetError:
            state.update(previous)
            self.safe_generation = previous_health
            raise

    def _initialize_base_recovery(self):
        if (self.progress["attempted"] or self.progress["successful"] or self.optimizer.state
                or self._amp_streak or self.sampler.spent_tokens or any(self.replay.consumed.values())
                or (self.prose is not None and self.prose.consumed)
                or any(self.progress["ledgers"]["spent_total"].values())
                or not self._base_retention_cache or not self.base_formal or not self.base_validation):
            raise RuntimeError("Base recovery requires restored state and fresh Base baselines")
        self._main_result(self._require_unused_safe_path)
        receipt = self._save_safe("base_retention_only", "initial-base-retention", initial_base=True)
        self.rollback(receipt["path"])
        if self._clock() >= self.config["campaign.startup_minutes"]:
            raise TimeoutError("Base recovery verification exceeded the Step-0 deadline")
        self._main_result(lambda: atomic_json(
            self.run_dir / "reports/initial_recovery.json",
            {**receipt, "role": "base_retention_only", "restore_verified": True}))
        self.log("Authenticated Base recovery verified; retained for severe-retention rollback")

    def _require_unused_safe_path(self):
        if (self.checkpoint.durable / "safe_best.pt").exists():
            raise RuntimeError("Fresh startup would overwrite an existing durable recovery checkpoint")

    def _verify_rank_local_recovery(self, phase, action):
        """Collect restore outcomes before any rank can enter the next update."""
        error = None
        result = None
        try:
            result = action()
        except Exception as exc:
            error = f"rank {self.rank}: {type(exc).__name__}: {exc}"
            if not self.use_dist:
                raise
            log(f"{phase} failed on {error}")
        failed = [message for message in dist_utils.all_gather_object(error) if message]
        if failed:
            raise RuntimeError(f"{phase} failed | {'; '.join(failed)}")
        return result

    def rollback(self, path):
        operation = "Rollback" if self.progress["attempted"] else "Initial Base restore"
        label = f"{operation} checkpoint verification and restore {path}"
        self._line(f"{operation} started | checkpoint={path} attempted={self.progress['attempted']:,}")
        with self._phase(label):
            tag, digest = self._verify_rank_local_recovery(label, lambda: self._restore_rollback(path))
        self._record_console_progress()
        self._line(f"{operation} completed on all {self.world} rank(s) | tag={tag} weights_sha256={digest} "
                   f"checkpoint={path} attempted={self.progress['attempted']:,} "
                   f"restored_successful={self.progress['successful']:,}; consumed exposure retained")

    def _restore_rollback(self, path):
        payload = load_checkpoint(Path(path), self.checkpoint.identity, verify_file=True)
        saved = payload["progress"]
        if saved["successful"] > self.progress["successful"]:
            raise ValueError("Rollback checkpoint is ahead of the active trajectory")
        restore_training_state(payload, self.model, self.optimizer, self.scaler, self.device)
        self.optimizer.zero_grad(set_to_none=True)
        discard_exposure(self.progress["ledgers"], saved["ledgers"])
        if self.is_main:
            self.sampler.preserve_exposure_on_rollback(saved["ledgers"]["applied"]["answer_content"])
        for key in ("update", "successful", "sft_sequences", "sft_tokens", "replay_tokens", "prose_tokens"):
            self.progress[key] = saved[key]
        self.training_continuation.clear()
        self._amp_streak = 0
        return payload["tag"], payload["weights_sha256"]

    def resume(self, path):
        label = f"Checkpoint resume {path}"
        self._line(f"{label} started")
        with self._phase(label):
            self._verify_rank_local_recovery(label, lambda: self._restore_resume(path))
        self._line(f"{label} completed on all {self.world} rank(s)")

    def _restore_resume(self, path):
        payload = load_checkpoint(path, self.checkpoint.identity, verify_file=True)
        state = restore_training_state(payload, self.model, self.optimizer, self.scaler, self.device)
        saved = state["progress"]
        self.startup_capacity = saved.get("startup_capacity")
        if not self.smoke and (not self.startup_capacity or not self.startup_capacity.get("passed")
                               or not self.startup_capacity.get("gate_b_passed")
                               or self.startup_capacity["selected_context"] != saved["context"]
                               or self.startup_capacity.get("planned_attempts") != saved["planned_data_attempts"]
                               or self.startup_capacity.get("schedule_policy") != CAPPED_PROGRESS_POLICY
                               or self.startup_capacity["nominal_scheduler_updates"] != state["scheduler"]["nominal_updates"]):
            raise RuntimeError("Recovery checkpoint lacks matching measured startup authorization")
        self.context_length = saved["context"]
        self.sampler = SftSampler(self.pack, self.config, seed=self.seed + 311,
                                  max_length=self.context_length)
        self.sampler.load_state(state["sampler"])
        self.replay.load_state(state["replay"])
        if self.prose is not None and state["prose"] is not None:
            self.prose.load_state(state["prose"])
        self.controller = Controller(self.controller.config, state["controller"])
        self.scheduler.nominal_updates = state["scheduler"]["nominal_updates"]
        self.planned_data_attempts = saved.get("planned_data_attempts")
        for attr, key in (("progress", None), ("safe_generation", "safe_generation"),
                          ("candidate_metrics", "candidates"), ("eval_overhead", "eval_overhead"),
                          ("training_continuation", "training_continuation"), ("microbatch", "microbatch"),
                          ("throughput", "throughput"), ("base_formal", "base_formal"),
                          ("base_validation", "base_validation"), ("_base_retention_cache", "base_fast"),
                          ("_amp_streak", "amp_streak")):
            setattr(self, attr, {k: saved[k] for k in self.progress} if key is None else saved[key])
        self.evaluated_b, self.evaluated_c = set(saved["evaluated_b"]), set(saved["evaluated_c"])
        self.evaluated_early_retention = set(saved.get("evaluated_early_retention", ()))
        self.started -= saved["minute"] * 60.0

    def tokenizer(self):
        from tokenizers import Tokenizer
        if getattr(self, "_tokenizer", None) is None:
            self._tokenizer = Tokenizer.from_file(str(self.root / "prepared_data/tokenizer.json"))
        return self._tokenizer

    # -- run and final candidate selection --------------------------------
    def run(self):
        with self._console_session():
            try:
                return self._run()
            except Exception as exc:
                log(f"Campaign failed on rank {dist_utils.env_rank()} | {type(exc).__name__}: {exc}")
                raise

    def _run(self):
        if not self.smoke and (not self.startup_capacity or not self.startup_capacity.get("passed")
                               or not self.startup_capacity.get("gate_b_passed")):
            raise RuntimeError("Production optimization is blocked by mandatory startup gates")
        self.stop_requested = False
        self._awaiting_post_rollback_update = False
        attempts_path = self.run_dir / "reports/tier_d_attempts.json"
        if attempts_path.exists():
            previous = json.loads(attempts_path.read_text())
            last_minute = max(item["minute"] for item in previous)
            if self.minute() < last_minute:
                self.started = time.monotonic() - last_minute * 60.0
            dist_utils.cleanup()
            return self._finish()
        if not self.smoke:
            self._record_console_progress()
            self._line(f"Production training started | context={self.context_length} "
                       f"attempted={self.progress['attempted']:,}/{self.planned_data_attempts} "
                       f"Step0_input_tok/s={self.throughput}")
        interval = int(self.config["campaign.checkpoint_every_updates"])
        try:
            while True:
                minute = self._clock()
                if self.max_updates is not None and self.progress["attempted"] >= self.max_updates:
                    break
                capped = (self.planned_data_attempts is not None
                          and self.progress["attempted"] >= self.planned_data_attempts)
                if capped and self._progress_milestones() is None:
                    self.controller.mark_stopped("planned capped exposure or mixture limit")
                    break
                if minute >= self.hard_stop:
                    self.controller.mark_stopped("training deadline")
                    break
                if not self.smoke:
                    early = next((attempt for attempt in EARLY_RETENTION_ATTEMPTS
                                  if attempt <= self.progress["attempted"]
                                  and attempt not in self.evaluated_early_retention), None)
                    tier_b = max((t for t in self.tier_b if self._milestone_due(t, minute) and t not in self.evaluated_b),
                                 default=None)
                    tier_c = max((t for t in self.tier_c if self._milestone_due(t, minute) and t not in self.evaluated_c),
                                 default=None)
                    b_metrics = None
                    rolled_back = False
                    if tier_b is not None:
                        self.evaluated_b.update(t for t in self.tier_b if t <= tier_b)
                        try:
                            if early is None:
                                b_metrics, rolled_back = self._tier("tier_b", tier_b, minute)
                            else:
                                b_metrics, rolled_back = self._tier("tier_b", tier_b, minute, early_attempt=early)
                        except TimeoutError as exc:
                            self.eval_overhead += self._clock() - minute
                            self._line(f"Tier B reference_minute={tier_b} budget exhausted: {exc}")
                    if early is not None and b_metrics is None:
                        start = self._clock()
                        try:
                            b_metrics, rolled_back = self._tier("early_retention", None, start, early_attempt=early)
                        except TimeoutError as exc:
                            self.eval_overhead += self._clock() - start
                            self.controller.mark_stopped(f"early retention attempt {early}: {exc}")
                            break
                    if self.stop_requested:
                        break
                    if tier_c is not None:
                        self.evaluated_c.update(t for t in self.tier_c if t <= tier_c)
                        start = self._clock()
                        if (not rolled_back and not self.budget.skip_strategic(
                                tier_c, self.eval_overhead, self.throughput) and start < self.hard_stop):
                            try:
                                _, rolled_back = self._tier("tier_c", tier_c, start, b_metrics)
                            except TimeoutError as exc:
                                self.eval_overhead += self._clock() - start
                                self._line(f"Tier C reference_minute={tier_c} budget exhausted: {exc}")
                        else:
                            self.log(f"Tier C {tier_c:g} skipped by rollback or timing guard")
                    if self.stop_requested:
                        break
                    if rolled_back or self._clock() >= self.hard_stop:
                        continue
                    if self._milestone_due(self.config["campaign.consolidation_minute"], minute) and self.controller.coefficients["prose"] > 0:
                        self.controller.end_prose(minute, "scheduled consolidation")
                # At the final attempt, run the due Tier B observation first,
                # but never reserve another batch or exceed the real deadline.
                if capped:
                    self.controller.mark_stopped("planned capped exposure or mixture limit")
                    break
                try:
                    attempt = self.progress["attempted"]
                    with self._phase(f"optimizer attempt {attempt + 1:,} (in flight)"):
                        stats = self.train_update(attempt)
                except ExhaustedError as exc:
                    self.controller.mark_stopped(str(exc))
                    break
                resumed = self._awaiting_post_rollback_update and not stats.skipped_amp
                self._record_console_progress(stats, resumed=resumed)
                if resumed:
                    self._awaiting_post_rollback_update = False
                if self._amp_streak >= int(self.config["controller.amp.max_consecutive_skips"]):
                    self.controller.mark_stopped("consecutive AMP skips")
                    break
                if not stats.skipped_amp and not self.smoke and self.progress["successful"] % interval == 0:
                    self._save("recovery", f"u{self.progress['attempted']:08d}")
        except (CheckpointBudgetError, CoordinatedOutOfMemory) as exc:
            self.controller.mark_stopped(str(exc))
        self._record_console_progress()
        self._line(f"Optimization ended | {self._terminal_reason()} | attempted={self.progress['attempted']:,}")
        dist_utils.cleanup()
        return self._finish()

    def _terminal_reason(self):
        for event in reversed(self.controller.state["events"]):
            action = event["action"]
            if action["type"] in ("stop", "stop_training", "export") or action.get("stop_after_rollback"):
                return action["reason"]
        if self.max_updates is not None and self.progress["attempted"] >= self.max_updates:
            return "bounded optimizer attempt limit"
        if not self.progress["attempted"]:
            return "no production optimization attempted"
        return "optimization ended without a recorded controller reason"

    def _finish(self):
        if not self.is_main:
            return None
        with self._phase("final candidate evaluation and export"):
            return self.finalize()

    def _fast_prescreen(self, deadline):
        continuation = self._evaluate_continuation(deadline=deadline)["continuation_ce"]
        fast = retention_ce(self.model, self.retention, self.device, deadline)
        generation = evaluate_generation(self.model, self.tokenizer(),
                                         self.panels / "strategic_generation.jsonl", self.device,
                                         96, deadline=deadline)
        return {"max_drift": max(retention_drift(fast, self._base_retention_cache).values()),
                "ce_cont": continuation, "repeat4": generation["repeat4"],
                "median_length": generation["median_answer_tokens"]}

    def _full_candidate(self, name, deadline):
        formal = {panel: retention_ce(self.model, windows, self.device, deadline)
                  for panel, windows in self.formal_retention.items()}
        drift = {panel: retention_drift(current, self.base_formal[panel])
                 for panel, current in formal.items()}
        tokenizer = self.tokenizer()
        generation = self._generation_report(False, deadline)
        continuation_ce = self._evaluate_continuation(deadline=deadline)["continuation_ce"]
        generation["historical_98"] = answer_ce_historical(
            self.model, tokenizer, self.historical / "heldout_98.jsonl", deadline)
        generation["historical_screening"] = generate_screening(
            self.model, tokenizer, self.historical / "screening_24.jsonl", deadline)
        generation["crossed"] = crossed_choices(
            self.model, tokenizer, self.historical / "crossed_16.jsonl", deadline)
        generation["behavioral_64"] = generate_behavioral(self.model, tokenizer, self.historical, deadline)
        generation["checkpoint"] = name
        module = self.model.module if hasattr(self.model, "module") else self.model
        generation["weights_sha256"] = weights_digest(module.state_dict())
        generation["formal_drift"] = drift
        summary = generation["generation"]
        strategic = {"ce_cont": continuation_ce, "repeat4": summary["repeat4"],
                     "median_length": summary["median_answer_tokens"]}
        generation["comparison_metrics"] = strategic
        atomic_json(self.run_dir / f"raw_generations/{name}.json", generation)
        return {"retention": formal, "drift": drift, "retention_gate_pass": formal_pass(drift),
                "behavioral_gate": "pending blinded human review", **strategic}

    def _evaluate_final_candidate(self, name, order, deadline):
        label = f"Final candidate {order}/4 {name}"
        self._line(f"{label} started")
        with self._phase(label):
            scored = self._full_candidate(name, deadline)
        self._line(f"{label} completed | formal_retention_pass={scored['retention_gate_pass']} "
                   f"continuation_ce={scored['ce_cont']:.4f} repeat4={scored['repeat4']:.4f} "
                   f"median_answer_tokens={scored['median_length']}")
        return scored

    def finalize(self):
        final_start = self.minute()
        summary_path = self.run_dir / "reports/final_summary.json"
        if summary_path.exists():
            return json.loads(summary_path.read_text())
        attempts_path = self.run_dir / "reports/tier_d_attempts.json"
        attempts = json.loads(attempts_path.read_text()) if attempts_path.exists() else []
        if attempts:
            final_start = attempts[0]["final_start"]
        def begin(name):
            attempts.append({"name": name, "minute": self.minute(), "final_start": final_start})
            atomic_json(attempts_path, attempts)
        already_attempted = {entry["name"] for entry in attempts}
        result = {"campaign": self.config.raw["campaign_id"], "progress": self.progress,
                  "controller": self.controller.state_dict(), "full_candidates": [],
                  "selected": None, "gpu_campaign_started": not self.smoke,
                  "minutes_elapsed": final_start}
        if self.smoke:
            return result
        result["termination_reason"] = self._terminal_reason()
        self._line("Final candidate evaluation and export started")
        safe_path = self.controller.state["last_safe_checkpoint"]
        module = self.model.module if hasattr(self.model, "module") else self.model
        if self.progress["successful"] > 0 and self.minute() < self.session_minutes - 1:
            try:
                final_receipt = self.checkpoint.final / "final.json"
                if attempts and final_receipt.exists():
                    final = json.loads(final_receipt.read_text())
                else:
                    final = self._export_checkpoint("final", self.progress, final=True)
                result["final_export"] = final
                result["final_export_role"] = "training_snapshot_pending_acceptance"
                if self.budget.start_final(self.minute(), final_start):
                    deadline = self._deadline(min(self.minute() + 3.5, self.budget.final_stop))
                    self._line("Final snapshot prescreen started")
                    with self._phase("final snapshot prescreen"):
                        candidate = self._fast_prescreen(deadline)
                    self._line(f"Final snapshot prescreen completed | eligible={eligible_candidate(candidate)} "
                               f"max_drift={candidate['max_drift']:+.6f} ce={candidate['ce_cont']:.4f} "
                               f"repeat4={candidate['repeat4']:.4f} median_tokens={candidate['median_length']}")
                    self.candidate_metrics[final["path"]] = {
                        **candidate, "update": self.progress["successful"], "minute": final_start,
                        "final": True}
            except (TimeoutError, CheckpointBudgetError) as exc:
                self.log(f"Final checkpoint or prescreen incomplete: {exc}")
        result["safe_checkpoint"] = safe_path
        eligible = select_unblended(self.candidate_metrics)
        full_count = len(attempts)
        best_state = None
        best = None
        records_path = self.run_dir / "reports/tier_d_completed.json"
        if records_path.exists():
            result["full_candidates"] = json.loads(records_path.read_text())
        best = best_technical_candidate(result["full_candidates"], unblended_only=True)
        if best:
            best_state = torch.load(best["checkpoint"], map_location="cpu",
                                    weights_only=True, mmap=True)["model"]

        def completed(record):
            result["full_candidates"].append(record)
            atomic_json(records_path, result["full_candidates"])

        seen = set()
        for path in eligible:
            if full_count >= 4 or not self.budget.start_final(self.minute(), final_start):
                break
            item = self.candidate_metrics[path]
            name = Path(path).stem
            if name in already_attempted:
                continue
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["model"]
            digest = weights_digest(state)
            if digest in seen:
                continue
            seen.add(digest)
            module.load_state_dict(state, strict=True)
            deadline = self._deadline(self.budget.candidate_deadline(self.minute(), final_start))
            begin(name)
            full_count += 1
            try:
                evaluated = self._evaluate_final_candidate(name, full_count, deadline)
            except TimeoutError as exc:
                self._line(f"Final candidate {name} timed out: {exc}")
                completed({"name": name, "status": str(exc)})
                continue
            record = {"name": name, "checkpoint": path, "checkpoint_sha256": file_sha256(Path(path)),
                      **item, **evaluated}
            completed(record)
            preferred = best_technical_candidate(result["full_candidates"], unblended_only=True)
            if preferred is record:
                best, best_state = record, state
        if best_state is not None and full_count < 4 and self.budget.start_final(self.minute(), final_start):
            base = starting_weights(self.root / "base.pt", self.config.base_sha256, self.config.model_config)
            for alpha in self.config["evaluation.blend_alphas"]:
                if full_count >= 4 or not self.budget.start_final(self.minute(), final_start):
                    break
                name = f"wise_ft_{alpha:.2f}"
                if name in already_attempted:
                    continue
                state = {key: torch.lerp(value, base[key], alpha) for key, value in best_state.items()}
                module.load_state_dict(state, strict=True)
                begin(name)
                full_count += 1
                deadline = self._deadline(self.budget.candidate_deadline(self.minute(), final_start))
                try:
                    evaluated = self._evaluate_final_candidate(name, full_count, deadline)
                    blended_progress = {**self.progress, "update": best["update"]}
                    receipt = self._export_checkpoint(name, blended_progress, final=True)
                    completed({"name": name, "alpha": alpha, "parent": best["name"],
                               "checkpoint": receipt["path"], "checkpoint_sha256": receipt["sha256"],
                               **evaluated})
                except (TimeoutError, CheckpointBudgetError) as exc:
                    self._line(f"Final candidate {name} incomplete: {exc}")
                    completed({"name": name, "status": str(exc)})
        result["best_unblended"] = best
        result["selected"] = best_technical_candidate(result["full_candidates"])
        result["selection_status"] = ("technical shortlist pending human semantic review" if result["selected"]
                                      else "no candidate cleared technical gates")
        result["comprehensive_evaluations_started"] = full_count
        atomic_json(summary_path, result)
        self._line("Final checksum export started")
        with self._phase("hashing final artifacts"):
            receipt = "".join(
                f"{file_sha256(path)}  {path.relative_to(self.run_dir).as_posix()}\n"
                for path in sorted(self.run_dir.rglob("*"))
                if path.is_file() and path.name != "artifact_hashes.txt" and not path.name.endswith(".tmp"))
            atomic_write(self.run_dir / "artifact_hashes.txt", lambda stream: stream.write(receipt.encode()))
        self._line(f"Final export completed | {result['selection_status']} | reason: {result['termination_reason']}")
        return result


def eligible_candidate(candidate):
    return (math.isfinite(candidate["ce_cont"]) and candidate["max_drift"] <= 0.05
            and candidate["repeat4"] <= 0.22 and candidate["median_length"] >= 12)


def select_unblended(pool):
    eligible = [path for path in pool if eligible_candidate(pool[path])]
    if not eligible:
        return []
    cont = min(eligible, key=lambda path: (pool[path]["ce_cont"], -pool[path]["minute"]))
    health = min(eligible, key=lambda path: (pool[path]["repeat4"], -pool[path]["median_length"],
                                             pool[path]["ce_cont"]))
    final = next((path for path in eligible if pool[path].get("final")), None)
    return list(dict.fromkeys(path for path in (cont, health, final) if path is not None))


def best_technical_candidate(records, *, unblended_only=False):
    """Use the same full-panel metrics and formal gate for both model families."""
    def qualified(record):
        if not record.get("checkpoint") or (unblended_only and "alpha" in record):
            return False
        return (formal_pass(record["drift"]) and math.isfinite(record["ce_cont"])
                and record["repeat4"] <= 0.22 and record["median_length"] >= 12)

    return min((record for record in records if qualified(record)),
               key=lambda record: (record["ce_cont"], record["repeat4"], -record["median_length"],
                                   "alpha" in record),
               default=None)
