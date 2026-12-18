"""Exact production-sampler capacity and resource bounds for campaign planning."""
from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_left, bisect_right
from itertools import accumulate

import numpy as np

from .runtime_data import ML, ML_REDISTRIBUTION_POLICY, ExhaustedError, SftSampler
from .timing import TIER_B_MINUTES, TIER_C_MINUTES


def sampler_config_sha256(config):
    settings = {key: config.raw[key] for key in ("data", "distributed", "context")}
    payload = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def audited_mixture_capacity(receipt, config, *, seed, train_manifest_sha256, context):
    if (receipt.get("policy") != ML_REDISTRIBUTION_POLICY or receipt["seed"] != seed or receipt["train_manifest_sha256"] != train_manifest_sha256
            or receipt["sampler_config_sha256"] != sampler_config_sha256(config)):
        raise ValueError("Production requires the audited seed, training pack, and sampler settings")
    return receipt["contexts"][str(context)]["complete_batches"]


def stream_limits(config, replay_tokens, prose_tokens, *, replay_segments=32):
    replay_target = int(config["distributed.replay_window_targets"])
    per_domain = int(config["distributed.replay_windows_per_domain"]) * replay_target
    replay_cap = config["data.replay_reuse_cap_epochs"]
    replay_updates = min(
        math.floor(n * replay_cap) // per_domain
        if n % replay_segments == 0 and n // replay_segments > replay_target else 0
        for n in replay_tokens.values())
    prose_per_update = (config["distributed.prose_windows_global"]
                        * config["distributed.prose_window_targets"])
    prose_updates = math.floor(prose_tokens * config["data.prose_reuse_cap_epochs"]) // prose_per_update
    return {"replay_batches": replay_updates, "prose_batches_if_active": prose_updates}


def trace_capacity(pack, config, seed, context, *, max_batches=None):
    """Simulate real full batches, with no updates or exposure in the live sampler."""
    sampler = SftSampler(pack, config, seed, max_length=context)
    size = int(config["distributed.sft_global_batch_sequences"])
    replay = (config["distributed.replay_windows_global"]
              * config["distributed.replay_window_targets"])
    positions = []
    batch_content = []
    batch_probabilities = []
    blocks = []
    exhausted = {}
    exhausted_sources = {}
    probabilities = dict.fromkeys(sampler.capabilities, 0.0)
    interval_draws = 0
    last_tokens = dict(sampler.capability_tokens)
    reason = "bounded simulation"
    while max_batches is None or len(positions) < max_batches:
        try:
            indices = sampler.select_update(size, len(positions), require_complete=True)
        except ExhaustedError as exc:
            reason = str(exc)
            break
        positions.append(int(np.sum(pack.lengths[indices].astype(np.int64) - 1)) + replay)
        batch_content.append(list(sampler.last_batch["answer_content"].values()))
        batch_probabilities.append([round(p, 9) for p in sampler.last_batch["mean_draw_probability"].values()])
        viable = sampler.available_pools()
        active_caps = {sampler.capabilities[c] for c, _ in viable}
        active_sources = {sampler.sources[src] for _, src in viable}
        for capability in set(sampler.capabilities) - active_caps:
            exhausted.setdefault(capability, len(positions))
        for source in set(sampler.sources) - active_sources:
            if sampler.unique_source[source]:
                exhausted_sources.setdefault(source, len(positions))
        for capability, probability in sampler.last_batch["mean_draw_probability"].items():
            probabilities[capability] += size * probability
        interval_draws += size
        if len(positions) % 100 == 0:
            blocks.append({"through_attempt": len(positions),
                           "answer_content": {k: v - last_tokens[k] for k, v in sampler.capability_tokens.items()},
                           "average_draw_probability": {k: v / interval_draws for k, v in probabilities.items()},
                           "cumulative_share": sampler.realization()["capability_share"]})
            probabilities = dict.fromkeys(sampler.capabilities, 0.0)
            interval_draws = 0
            last_tokens = dict(sampler.capability_tokens)
    if interval_draws:
        blocks.append({"through_attempt": len(positions),
                       "answer_content": {k: v - last_tokens[k] for k, v in sampler.capability_tokens.items()},
                       "average_draw_probability": {k: v / interval_draws for k, v in probabilities.items()},
                       "cumulative_share": sampler.realization()["capability_share"]})
    remaining_usable = dict.fromkeys(sampler.capabilities, 0)
    for (cap, src), pool in sampler.pools.items():
        uses = sampler.per_example_cap - sampler.per_example[pool]
        room = sampler.source_limits[sampler.sources[src]] - sampler.source_tokens[sampler.sources[src]]
        remaining_usable[sampler.capabilities[cap]] += min(room, int(uses @ sampler.answer_tokens[pool]))
    for cap in remaining_usable:
        remaining_usable[cap] = min(remaining_usable[cap], sampler.capability_limits[cap] - sampler.capability_tokens[cap])
    transition = sampler.ml_transition
    initial_batches = transition["attempt"] - 1 if transition else len(positions)
    initial_tokens = (transition or {}).get("capability_tokens", sampler.capability_tokens)
    post_tokens = {k: v - initial_tokens[k] for k, v in sampler.capability_tokens.items()}
    allowances = {"global": sampler.global_limit - sampler.spent_tokens,
                  "sources": {k: v - sampler.source_tokens[k] for k, v in sampler.source_limits.items()},
                  "capabilities": {k: v - sampler.capability_tokens[k] for k, v in sampler.capability_limits.items()}}
    return {"context": context, "complete_batches": len(positions), "reason": reason,
            "ml_transition": transition,
            "initial_trajectory": {"complete_batches_before_transition_attempt": initial_batches,
                                   "primary_input_positions_before_transition_attempt": sum(positions[:initial_batches]),
                                   "capability_targets_before_transition": initial_tokens,
                                   "target_weights": sampler.mixture},
            "post_ml_capability_spent": post_tokens,
            "post_ml_capability_share": {k: v / max(1, sum(post_tokens.values())) for k, v in post_tokens.items()},
            "exhausted_after_complete_batch_by_capability": exhausted,
            "exhausted_after_complete_batch_by_source": exhausted_sources,
            "terminal_missing_capabilities": sorted(sampler.last_unavailable - {ML}) if reason != "bounded simulation" else [],
            "input_positions_with_primary_replay": sum(positions),
            "per_attempt_primary_input_positions": positions,
            "per_attempt_capability_order": sampler.capabilities,
            "per_attempt_answer_content_by_capability": batch_content,
            "per_attempt_mean_draw_probability": batch_probabilities,
            "eos_targets": len(positions) * size,
            "replay_targets_per_domain_at_sft_limit": len(positions) * (
                config["distributed.replay_windows_per_domain"] * config["distributed.replay_window_targets"]),
            "remaining_allowances": allowances,
            "remaining_spend_upper_bound_by_capability": remaining_usable,
            "eligible_rows": int(sampler.eligible.sum()),
            "eligible_rows_by_source": {name: int((sampler.eligible & (sampler.source_array == code)).sum())
                                        for code, name in enumerate(sampler.sources)},
            "unique_answer_content_by_source": sampler.unique_source,
            "unique_answer_content_by_capability": sampler.unique_capability,
            "source_spent": sampler.source_tokens, "capability_spent": sampler.capability_tokens,
            "source_example_max": int(sampler.per_example.max(initial=0)),
            "checkpoints": blocks, **sampler.realization()}


def optimization_minutes(config, hard_stop):
    tier_b = sum(minute <= hard_stop for minute in config["campaign.tier_b_times_minutes"])
    tier_c = sum(minute <= hard_stop for minute in config["campaign.tier_c_times_minutes"])
    reserved = config["campaign.startup_minutes"] + tier_b * TIER_B_MINUTES + tier_c * TIER_C_MINUTES
    return min(config["campaign.training_target_minutes"], max(0.0, hard_stop - reserved))


def nominal_update_budget(available_minutes, seconds_per_update, capacity):
    if not math.isfinite(seconds_per_update) or seconds_per_update <= 0:
        raise ValueError("Expected finite positive measured seconds per optimizer attempt")
    if not math.isfinite(available_minutes) or available_minutes <= 0:
        raise ValueError("No optimization time remains")
    throughput = math.floor(available_minutes * 60 / seconds_per_update)
    budget = min(throughput, capacity["complete_batches"], capacity["replay_batches"])
    if budget < 1:
        raise ValueError("Insufficient throughput or capped data for one complete optimizer update")
    return budget


def measured_primary_capacity(config, trace, replay_tokens, measured, *, elapsed_minutes, train_stop):
    """Decide Gate C using the selected context and the legal primary batch prefix."""
    target = config["campaign.training_target_minutes"]
    speed = measured["seconds_per_update"]
    rate = measured["input_tokens_per_second"]
    if not all(math.isfinite(value) and value > 0 for value in (speed, rate)):
        raise ValueError("Step 0 must supply finite positive attempt time and non-padding throughput")
    start = config["campaign.startup_minutes"]
    available = max(0.0, optimization_minutes(config, train_stop) - max(0.0, elapsed_minutes - start))
    positions = trace["per_attempt_primary_input_positions"]
    complete = trace["complete_batches"]
    if len(positions) != complete or sum(positions) != trace["input_positions_with_primary_replay"]:
        raise ValueError("Invalid audited primary input-position trajectory")
    replay_batches = stream_limits(config, replay_tokens, 0)["replay_batches"]
    permitted = min(complete, replay_batches)
    available_positions = sum(positions[:permitted])
    required_positions = math.ceil(target * 60 * rate)
    required_attempts = math.ceil(target * 60 / speed)
    missing_positions = max(0, required_positions - available_positions)
    missing_attempts = max(0, required_attempts - permitted)
    passed = available >= target and missing_positions == 0 and missing_attempts == 0

    # Profiles of unprepared batches are unknown. Separate exact audited deficits
    # from the acquisition projection under the observed terminal primary profile.
    missing_sft_positions = max(0, required_positions - sum(positions))
    projected_extra_sft_attempts = max(0, required_attempts - complete,
                                      math.ceil(missing_sft_positions / (rate * speed)))
    replay_required_attempts = (max(required_attempts, bisect_left(list(accumulate(positions)), required_positions) + 1)
                                if not missing_sft_positions else complete + projected_extra_sft_attempts)
    transition = trace["ml_transition"]
    phase = trace["post_ml_capability_spent"] if transition else trace["capability_spent"]
    phase_batches = complete - (transition["attempt"] - 1 if transition else 0)
    weights = transition["target_weights"] if transition else trace["initial_trajectory"]["target_weights"]
    per_domain = config["distributed.replay_windows_per_domain"] * config["distributed.replay_window_targets"]
    replay_cap = config["data.replay_reuse_cap_epochs"]
    capabilities = {}
    for name, weight in weights.items():
        tokens = math.ceil(projected_extra_sft_attempts * sum(phase.values()) / max(1, phase_batches) * weight)
        remaining = trace["remaining_spend_upper_bound_by_capability"][name]
        capabilities[name] = {
            "eligible_packed_answer_content": trace["unique_answer_content_by_capability"][name],
            "capped_exposure_consumed_at_sft_limit": trace["capability_spent"][name],
            "remaining_current_exposure_upper_bound": remaining,
            "projected_additional_content_targets": tokens,
            "projected_additional_eligible_unique_tokens_at_three_reuses_lower_bound":
                math.ceil(max(0, tokens - remaining) / 3),
        }
    return {
        "passed": passed, "selected_context": trace["context"], "primary_only": True,
        "target_optimization_minutes": target, "startup_elapsed_minutes": elapsed_minutes,
        "remaining_optimization_minutes_after_reserves": available,
        "nonpadding_input_tokens_per_second": rate, "seconds_per_optimizer_attempt": speed,
        "sft_attempt_capacity": complete, "replay_attempt_capacity": replay_batches,
        "permitted_attempts": permitted, "required_attempts_at_measured_cadence": required_attempts,
        "missing_attempts_at_measured_cadence": missing_attempts,
        "required_primary_input_positions": required_positions,
        "available_primary_input_positions": available_positions, "missing_primary_input_positions": missing_positions,
        "attempt_rate_capacity_minutes": permitted * speed / 60,
        "input_token_rate_capacity_minutes": available_positions / rate / 60,
        "supported_optimization_minutes": min(available, permitted * speed / 60, available_positions / rate / 60),
        "nominal_scheduler_updates": nominal_update_budget(target, speed, {
            "complete_batches": complete, "replay_batches": replay_batches}) if passed else None,
        "terminal_sft_capabilities": trace["terminal_missing_capabilities"],
        "source_reuse_caps": config["data.per_source_reuse_caps"],
        "global_sft_reuse_cap": config["data.global_sft_reuse_cap_epochs"],
        "ml_capability_reuse_cap": config["data.ml_capability_reuse_cap_epochs"],
        "per_example_reuse_cap": config["data.per_example_reuse_cap"],
        "remaining_allowances_at_sft_limit": trace["remaining_allowances"],
        "capability_projection": capabilities,
        "replay_requirement_includes_projected_sft_batches": bool(missing_sft_positions),
        "replay_by_domain": {domain: {"eligible_unique_tokens": unique, "reuse_cap": replay_cap,
            "required_targets_at_measured_cadence": required_attempts * per_domain,
            "required_targets_for_primary_capacity": replay_required_attempts * per_domain,
            "additional_unique_tokens_for_primary_capacity": max(0, math.ceil(replay_required_attempts * per_domain / replay_cap) - unique)}
            for domain, unique in replay_tokens.items()},
    }


CAPPED_PROGRESS_POLICY = "owner-capped-progress-v1"

def capped_primary_capacity(config, trace, replay_tokens, measured, *, elapsed_minutes, train_stop):
    """Authorize the largest audited primary prefix fitting the original wall budget.

    Preserve the full-duration diagnostic; it is no longer the authorization criterion.
    Progress is charged on attempted batches (including skips and discarded updates).
    """
    result = measured_primary_capacity(config, trace, replay_tokens, measured,
                                       elapsed_minutes=elapsed_minutes, train_stop=train_stop)
    available = result["remaining_optimization_minutes_after_reserves"]
    by_time = math.floor(available * 60 / measured["seconds_per_update"])
    by_positions = bisect_right(list(accumulate(trace["per_attempt_primary_input_positions"])),
                               math.floor(available * 60 * measured["input_tokens_per_second"]))
    planned = min(result["permitted_attempts"], by_time, by_positions)
    # All ten distinct Tier B observations must be possible, not merely one update.
    start = config["campaign.startup_minutes"]
    end = config["campaign.training_deadline_minute"]
    b = config["campaign.tier_b_times_minutes"]
    c = config["campaign.tier_c_times_minutes"]
    labels = sorted(set(b) | set(c) | {config["campaign.consolidation_minute"]})
    milestones = {str(t): math.ceil(planned * (t - start) / (end - start)) for t in labels}
    distinct = len(set(milestones.values())) == len(labels) and min(milestones.values()) >= 1
    passed = elapsed_minutes <= start and planned > 0 and distinct
    result.update(full_duration_capacity_passed=result["passed"],
                  schedule_policy=CAPPED_PROGRESS_POLICY, passed=passed,
                  planned_attempts=planned, milestone_attempts=milestones,
                  nominal_scheduler_updates=planned if passed else None,
                  planned_primary_input_positions=sum(trace["per_attempt_primary_input_positions"][:planned]),
                  planned_attempt_rate_minutes=planned * measured["seconds_per_update"] / 60,
                  planned_input_rate_minutes=sum(trace["per_attempt_primary_input_positions"][:planned]) / measured["input_tokens_per_second"] / 60)
    return result
