"""Objective computation with explicit valid-target accounting.

Every metric is returned as a raw sum plus a count.  Nothing is normalized at
microbatch level; callers divide once by the global count.  This is the defect
identified in FCL-02 and re-tested here.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class BatchPlan:
    input_ids: torch.Tensor            # [B, T]
    position_mask: torch.Tensor        # [B, T-1] bool
    target_indices: torch.Tensor       # [N]
    answer_positions: torch.Tensor     # [N] content index, EOS = answer length
    is_eos: torch.Tensor               # [N] bool
    example_index: torch.Tensor        # [N]
    capability: torch.Tensor           # [N] int64
    valid_content: int
    valid_eos: int


def build_sft_plan(sequences: list[list[int]], answer_starts: list[int],
                   capabilities: list[int], pad_id: int = 0) -> BatchPlan:
    if len(sequences) != len(answer_starts) or len(sequences) != len(capabilities):
        raise ValueError("sequence/boundary/capability length mismatch")
    batch = len(sequences)
    max_len = (max(len(seq) for seq in sequences) + 14) // 16 * 16 + 1
    input_ids = torch.full((batch, max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((batch, max_len - 1), dtype=torch.bool)
    target_indices = []
    answer_positions = []
    is_eos = []
    example_index = []
    capability_list = []
    valid_content = valid_eos = 0
    for row, (seq, start) in enumerate(zip(sequences, answer_starts)):
        length = len(seq)
        if seq[-1] != pad_id or pad_id in seq[:-1]:
            raise ValueError("sequence must end with EOS")
        if not (0 < start < length - 1):
            raise ValueError("invalid answer boundary")
        input_ids[row, :length] = torch.tensor(seq, dtype=torch.long)
        mask[row, start - 1:length - 1] = True
        answer_tokens = length - 1 - start
        for offset in range(answer_tokens + 1):
            target_indices.append(row * (max_len - 1) + start - 1 + offset)
            answer_positions.append(offset)
            is_eos.append(offset == answer_tokens)
            example_index.append(row)
            capability_list.append(capabilities[row])
        valid_content += answer_tokens
        valid_eos += 1
    return BatchPlan(
        input_ids=input_ids,
        position_mask=mask,
        target_indices=torch.tensor(target_indices, dtype=torch.long),
        answer_positions=torch.tensor(answer_positions, dtype=torch.long),
        is_eos=torch.tensor(is_eos, dtype=torch.bool),
        example_index=torch.tensor(example_index, dtype=torch.long),
        capability=torch.tensor(capability_list, dtype=torch.long),
        valid_content=valid_content,
        valid_eos=valid_eos,
    )


def _accumulate(store: dict, key: str, values: torch.Tensor) -> None:
    total, count = store.get(key, (None, 0))
    if values.numel() == 0:
        return
    values = values.float()
    total = values.sum() if total is None else total + values.sum()
    store[key] = (total, count + values.numel())


def sft_loss(model, plan: BatchPlan, n_capabilities: int,
             device: torch.device, compute_eos_probability: bool = True):
    """Return (loss_sum_scalar, metrics) for one SFT microbatch.

    ``loss_sum_scalar`` is the raw sum of CE over answer content + EOS targets.
    It is differentiable; metrics are detached FP32 sums/counts.
    """
    input_ids = plan.input_ids.to(device, non_blocking=True)
    positions = plan.target_indices.to(device, non_blocking=True)
    logits = model(input_ids, supervised_positions=positions)
    flat_targets = input_ids[:, 1:].reshape(-1)
    targets = flat_targets.index_select(0, positions)
    ce = F.cross_entropy(logits.float(), targets, reduction="none")
    loss_sum = ce.sum()

    with torch.no_grad():
        metrics: dict[str, tuple[torch.Tensor, int]] = {}
        ce_detached = ce.detach()
        answer_positions = plan.answer_positions.to(device)
        is_eos = plan.is_eos.to(device)
        capability = plan.capability.to(device)
        content = ~is_eos
        _accumulate(metrics, "answer_content", ce_detached[content])
        _accumulate(metrics, "eos", ce_detached[is_eos])
        _accumulate(metrics, "first_token", ce_detached[content & (answer_positions == 0)])
        _accumulate(metrics, "pos_2_8", ce_detached[content & (answer_positions >= 1) & (answer_positions <= 7)])
        _accumulate(metrics, "pos_9_16", ce_detached[content & (answer_positions >= 8) & (answer_positions <= 15)])
        _accumulate(metrics, "continuation", ce_detached[content & (answer_positions >= 1)])
        _accumulate(metrics, "pos_17_plus", ce_detached[content & (answer_positions >= 16)])
        for code in range(n_capabilities):
            _accumulate(metrics, f"capability_{code}", ce_detached[content & (capability == code)])
        if compute_eos_probability and content.any():
            logits_content = logits.float()[content]
            log_z = torch.logsumexp(logits_content, dim=-1)
            p_eos = torch.exp(logits_content[:, 0] - log_z)
            _accumulate(metrics, "nonterminal_eos_probability", p_eos)
    return loss_sum, metrics


def replay_loss(model, input_ids: torch.Tensor, device: torch.device, domains=()):
    """Sum CE over authentic windows and preserve each domain's raw totals."""
    input_ids = input_ids.to(device, non_blocking=True)
    logits = model(input_ids, use_precomputed_rope=False)
    targets = input_ids[:, 1:]
    ce = F.cross_entropy(logits[:, :-1, :].float().transpose(1, 2),
                         targets, reduction="none")
    loss = ce.sum()
    metrics = {"replay": (loss.detach(), targets.numel())}
    for row, domain in enumerate(domains):
        _accumulate(metrics, f"replay_{domain}", ce[row].detach())
    return loss, metrics


def prose_loss(model, input_ids: torch.Tensor, device: torch.device):
    input_ids = input_ids.to(device, non_blocking=True)
    logits = model(input_ids, use_precomputed_rope=False)
    targets = input_ids[:, 1:].reshape(-1)
    ce = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)),
                         targets, reduction="sum")
    return ce, {"prose": (ce.detach(), int(targets.numel()))}


def merge_metrics(target: dict, source: dict) -> None:
    for key, (total, count) in source.items():
        old_total, old_count = target.get(key, (None, 0))
        target[key] = ((total if old_total is None else old_total + total), old_count + count)


def metrics_to_floats(metrics: dict) -> dict:
    out = {}
    for key, (total, count) in metrics.items():
        if count:
            out[key] = {"sum": float(total), "count": int(count), "mean": float(total) / count}
    return out


class CoordinatedOutOfMemory(RuntimeError):
    """Every rank has left the update before a synchronized backward."""


def backward_update(model, steps, weights, scaler, device, amp, n_capabilities, world):
    """Accumulate one globally normalized update through the wrapped forward."""
    from contextlib import nullcontext
    from .dist_utils import all_reduce_sum, all_gather_object

    streams = ("sft", "replay", "prose")
    denominators = torch.zeros(len(streams), dtype=torch.int64, device=device)
    for stream, batch, _ in steps:
        if stream == "prose" and isinstance(batch, tuple):
            count = int(batch[1].sum())
        elif stream == "sft":
            count = batch.valid_content + batch.valid_eos
        else:
            count = batch.shape[0] * (batch.shape[1] - 1)
        denominators[streams.index(stream)] += count
    counts = dict(zip(streams, all_reduce_sum(denominators).tolist()))
    metrics = {}
    oom = torch.zeros((), dtype=torch.int32, device=device)
    amp_dtype = torch.float16 if isinstance(amp, bool) else amp
    amp = bool(amp)
    for index, (stream, batch, domains) in enumerate(steps):
        synchronize = world > 1 and index == len(steps) - 1
        sync = model.no_sync() if world > 1 and not synchronize else nullcontext()
        with sync:
            try:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                    if stream == "sft":
                        loss, observed = sft_loss(model, batch, n_capabilities, device,
                                                  compute_eos_probability=False)
                    elif stream == "replay":
                        loss, observed = replay_loss(model, batch, device, domains)
                    elif isinstance(batch, tuple):
                        ids, mask = (value.to(device, non_blocking=True) for value in batch)
                        logits = model(ids, position_mask=mask)
                        loss = F.cross_entropy(logits.float(), ids[:, 1:][mask], reduction="sum")
                        observed = {"prose": (loss.detach(), int(mask.sum()))}
                    else:
                        loss, observed = prose_loss(model, batch, device)
                    normalized = loss * (world * weights[stream] / counts[stream])
            except torch.OutOfMemoryError:
                if not amp:
                    raise
                oom.fill_(1)
            if amp and all_reduce_sum(oom).item():
                raise CoordinatedOutOfMemory("out of memory during the model forward")
            try:
                scaler.scale(normalized).backward()
            except torch.OutOfMemoryError:
                if not amp or synchronize:
                    raise
                oom.fill_(1)
            if amp and not synchronize and all_reduce_sum(oom).item():
                raise CoordinatedOutOfMemory("out of memory during unsynchronized backward")
        merge_metrics(metrics, observed)
    keys = sorted({key for keys in all_gather_object(tuple(metrics)) for key in keys})
    totals = torch.zeros((len(keys), 2), dtype=torch.float64, device=device)
    for row, key in enumerate(keys):
        if key in metrics:
            totals[row, 0], totals[row, 1] = metrics[key]
    reduced = all_reduce_sum(totals).tolist()
    return counts, dict(zip(keys, reduced))


def optimizer_step(model, optimizer, scaler, device, grad_clip):
    """Apply a finite update on every rank, or skip it on every rank."""
    from .dist_utils import all_reduce_sum

    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    nonfinite = (~torch.isfinite(norm)).to(device=device, dtype=torch.int64)
    skipped = bool(all_reduce_sum(nonfinite).item())
    if skipped and scaler.is_enabled():
        scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
        state = scaler.state_dict()
        state["_growth_tracker"] = 0
        scaler.load_state_dict(state)
    else:
        if not skipped:
            scaler.step(optimizer)
        scaler.update()
    return skipped, float(norm) if not skipped else None
