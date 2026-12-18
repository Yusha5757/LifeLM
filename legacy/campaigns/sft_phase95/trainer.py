"""Full-weight SFT with a supervised-token denominator per optimizer update."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import math
import os
import random

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .data import EOS, IGNORE_INDEX, collate


@dataclass(frozen=True)
class Settings:
    epochs: int = 2
    microbatch_size: int = 4
    gradient_accumulation: int = 8
    learning_rate: float = 2e-5
    warmup_fraction: float = 0.08
    clip_norm: float = 1.0
    weight_decay: float = 0.01
    seed: int = 9513
    shard_count: int | None = None
    projection: str = "selected"
    precision: str = "fp32"
    sdpa: str = "auto"

    def __post_init__(self):
        if (not 1 <= self.epochs <= 2 or min(self.microbatch_size, self.gradient_accumulation) < 1
                or not math.isfinite(self.learning_rate) or self.learning_rate <= 0
                or not 0 < self.warmup_fraction < 1 or not math.isfinite(self.clip_norm)
                or self.clip_norm <= 0 or not math.isfinite(self.weight_decay) or self.weight_decay < 0
                or (self.shard_count is not None and self.shard_count < 1)):
            raise ValueError("Invalid SFT schedule or optimizer settings")
        if (self.projection not in ("selected", "dense") or self.precision not in ("fp32", "fp16")
                or self.sdpa not in ("auto", "efficient", "math")):
            raise ValueError("Invalid projection, precision or attention backend")


@dataclass
class Progress:
    attempted_updates: int = 0
    successful_updates: int = 0
    skipped_updates: int = 0
    examples: int = 0
    input_positions: int = 0
    padded_positions: int = 0
    supervised_targets: int = 0
    eos_targets: int = 0

    def record(self, totals, applied):
        self.attempted_updates += 1
        self.successful_updates += int(applied)
        self.skipped_updates += int(not applied)
        for key in ("examples", "input_positions", "padded_positions", "supervised_targets", "eos_targets"):
            setattr(self, key, getattr(self, key) + getattr(totals, key))


@dataclass
class Totals:
    examples: int = 0
    input_positions: int = 0
    padded_positions: int = 0
    supervised_targets: int = 0
    eos_targets: int = 0

    def add(self, batch, eos_count):
        self.examples += batch.examples
        self.input_positions += batch.input_positions
        self.padded_positions += batch.padded_positions
        self.supervised_targets += batch.targets
        self.eos_targets += eos_count

    def metrics(self, sums):
        all_loss, answer_loss, eos_loss = sums
        answer_count = self.supervised_targets - self.eos_targets
        return {
            **asdict(self), "answer_targets": answer_count,
            "supervised_loss": all_loss / self.supervised_targets,
            "answer_loss": answer_loss / answer_count if answer_count else None,
            "eos_loss": eos_loss / self.eos_targets if self.eos_targets else None,
        }


def configure_runtime(device, settings, threads):
    if threads < 1:
        raise ValueError("Thread count must be positive")
    if device.type not in ("cpu", "cuda") or (device.type == "cpu" and settings.precision != "fp32"):
        raise ValueError("Use CPU FP32 or a supported CUDA device")
    if device.type == "cpu" and settings.sdpa == "efficient":
        raise ValueError("The efficient SDPA option requires CUDA")

    if device.type == "cuda":
        # Set before the first CUDA operation for deterministic CUDA BLAS.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if os.environ["CUBLAS_WORKSPACE_CONFIG"] not in (":4096:8", ":16:8"):
            raise ValueError("Set a deterministic CUBLAS_WORKSPACE_CONFIG before CUDA initialization")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this PyTorch environment")
        if torch.cuda.get_device_capability(device)[0] < 7:
            raise RuntimeError("The CUDA path requires compute capability 7.0 or later")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    random.seed(settings.seed)
    torch.manual_seed(settings.seed)


def environment(device):
    return {
        "torch": str(torch.__version__), "device": str(device), "threads": torch.get_num_threads(),
        "torch_cuda": torch.version.cuda, "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "capability": list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG") if device.type == "cuda" else None,
    }


def attention_context(settings):
    if settings.sdpa == "auto":
        return nullcontext()
    backend = SDPBackend.EFFICIENT_ATTENTION if settings.sdpa == "efficient" else SDPBackend.MATH
    return sdpa_kernel(backend)


def warmup_steps(total_updates, settings):
    if total_updates < 1:
        raise ValueError("The schedule requires at least one update")
    return max(1, round(total_updates * settings.warmup_fraction))


def build_optimizer(model, settings, total_updates):
    # In LifeLM v0.2 the normalization gains and biases are one-dimensional.
    decay = [param for param in model.parameters() if param.ndim >= 2]
    no_decay = [param for param in model.parameters() if param.ndim < 2]
    if any(not param.requires_grad for param in model.parameters()):
        raise ValueError("The primary SFT path requires all model parameters to be trainable")
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": settings.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=settings.learning_rate, betas=(0.9, 0.95), eps=1e-8,
    )
    warmup = warmup_steps(total_updates, settings)

    def multiplier(completed):
        if completed < warmup:
            return (completed + 1) / warmup
        return max(0, total_updates - completed) / (total_updates - warmup + 1)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    scaler = torch.amp.GradScaler("cuda", enabled=settings.precision == "fp16")
    return optimizer, scheduler, scaler


def loss_sums(model, inputs, labels, projection):
    """Return a differentiable CE numerator and detached answer and EOS numerators."""
    targets = labels.flatten()
    if projection == "selected":
        supervised = targets.ne(IGNORE_INDEX)
        targets = targets[supervised]

        def select_head_inputs(_head, args):
            return (args[0].flatten(0, 1)[supervised],)

        # The native forward still owns embedding, RoPE, attention, and normalization.
        with model.lm_head.register_forward_pre_hook(select_head_inputs):
            logits = model(inputs)
    else:
        logits = model(inputs).flatten(0, 1)
    per_target = F.cross_entropy(logits.float(), targets, ignore_index=IGNORE_INDEX, reduction="none")
    eos = targets.eq(EOS)
    return per_target.sum(), per_target.detach().masked_fill(eos, 0).sum(), per_target.detach().masked_fill(~eos, 0).sum()


def batch_loss(model, batch, device, settings):
    inputs = batch.input_ids.to(device)
    labels = batch.labels.to(device)
    with attention_context(settings), torch.autocast(device.type, dtype=torch.float16,
                                                     enabled=settings.precision == "fp16"):
        return loss_sums(model, inputs, labels, settings.projection)


def train_update(model, examples, update, optimizer, scheduler, scaler, device, settings, progress):
    """Consume one planned update. Weight each microbatch by its supervised targets."""
    batches = [collate([examples[i] for i in indices]) for indices in update.batches]
    denominator = sum(batch.targets for batch in batches)
    if denominator == 0:
        raise ValueError("Optimizer update has no supervised targets")
    learning_rate = optimizer.param_groups[0]["lr"]
    optimizer.zero_grad(set_to_none=True)
    model.train()
    totals = Totals()
    sums = torch.zeros(3, dtype=torch.float64, device=device)
    for batch in batches:
        loss, answer, eos = batch_loss(model, batch, device, settings)
        scaler.scale(loss / denominator).backward()
        sums += torch.stack((loss.detach(), answer, eos))
        totals.add(batch, int(batch.labels.eq(EOS).sum()))

    scaler.unscale_(optimizer)
    parameters = list(model.parameters())
    gradients = [param.grad for param in parameters if param.grad is not None]
    norm = torch.nn.utils.get_total_norm(gradients)
    finite = bool(torch.isfinite(norm))
    scale = scaler.get_scale()
    if finite:
        torch.nn.utils.clip_grads_with_norm_(parameters, settings.clip_norm, norm)
    elif not scaler.is_enabled() or all(bool(torch.isfinite(grad).all()) for grad in gradients):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("Gradient norm overflow without recoverable FP16 non-finite gradients")
    # For AMP overflow, unscale_ already recorded the non-finite values.
    scaler.step(optimizer)
    scaler.update()
    applied = finite and scaler.get_scale() >= scale
    if applied:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    progress.record(totals, applied)
    loss_values = [v if math.isfinite(v) else None for v in sums.tolist()]
    metrics = (totals.metrics(loss_values) if all(v is not None for v in loss_values)
               else {**asdict(totals), "answer_targets": totals.supervised_targets - totals.eos_targets,
                     "supervised_loss": None, "answer_loss": None, "eos_loss": None})
    return {**metrics, "applied": applied, "lr": learning_rate,
            "unclipped_grad_norm": float(norm) if finite else None, "loss_scale": scale}


@torch.inference_mode()
def evaluate_loss(model, examples, device, settings):
    """Report disjoint answer and EOS CE on the independent validation rows."""
    was_training = model.training
    model.eval()
    totals = Totals()
    sums = torch.zeros(3, dtype=torch.float64, device=device)
    try:
        for start in range(0, len(examples), settings.microbatch_size):
            batch = collate(examples[start:start + settings.microbatch_size])
            sums += torch.stack(batch_loss(model, batch, device, settings))
            totals.add(batch, int(batch.labels.eq(EOS).sum()))
    finally:
        model.train(was_training)
    values = sums.tolist()
    if not all(math.isfinite(v) for v in values):
        raise FloatingPointError("Non-finite SFT validation loss")
    return totals.metrics(values)
