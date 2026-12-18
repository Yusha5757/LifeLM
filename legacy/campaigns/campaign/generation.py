"""Masked batching for the frozen backend. Sampling and stopping reuse LifeLM."""
from dataclasses import dataclass, field
import inspect
import statistics
import time

import torch
from torch.nn import functional as F

from lifelm_v02_week_3.inference.engine import AdaptiveRepetition, generate_ids
from lifelm_v02_week_3.inference.sampling import sample_next
from lifelm_v02_week_3.inference.stopping import (
    detect_generation_stop, detect_repetition, detect_sentence_boundary,
    detect_short_repetition, repeated_sentences,
)

SAMPLER_KEYS = set(inspect.signature(sample_next).parameters) - {
    "logits", "rng", "recent_ids", "suppress_eos", "strict_eos_mask", "forced_id",
    "diagnostics", "diagnostic_top_k",
}
STOP_KEYS = {"max_new_tokens", "effective_context", "prompt_mode", "repetition_scope",
             "repetition_guard", "repetition_threshold", "short_cycle_detection",
             "sentence_repetition_threshold", "min_new_tokens", "eos_stopping", "eos_suppression",
             "soft_stop_tokens", "custom_stop_tokens", "custom_stop_strings",
             "role_delimiter_stopping", "adaptive_repetition", "forced_token_ids",
             "candidate_count", "candidate_ranking", "length_exponent", "quality_retry",
             "kv_cache_enabled", "context_budget", "output_reservation", "input_truncation"}


def check_settings(settings):
    unknown = set(settings) - SAMPLER_KEYS - STOP_KEYS
    if unknown:
        raise ValueError(f"Unsupported campaign controls: {sorted(unknown)}")
    if settings.get("eos_id", 0) != 0:
        raise ValueError("The frozen tokenizer uses EOS 0")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass
class Row:
    prompt: list
    budget: int
    seed: int
    generated: list = field(default_factory=list)
    reason: str | None = None
    logps: list = field(default_factory=list)
    entropies: list = field(default_factory=list)
    eos_event: str | None = None
    times: list = field(default_factory=list)


class BatchForward:
    """A contiguous append-only KV cache. Per-row semantic positions exclude padding."""
    def __init__(self, model, rows, capacity=None):
        self.model = model
        self.device = model.token_embedding.weight.device
        self.dtype = model.token_embedding.weight.dtype
        self.rows = rows
        self.capacity = capacity
        self.length = 0
        self.cache = []
        if capacity:
            dims = (rows, model.config["num_heads"], capacity,
                    model.config["d_model"] // model.config["num_heads"])
            for _ in model.blocks:
                self.cache.append((torch.empty(dims, device=self.device, dtype=self.dtype),
                                   torch.empty(dims, device=self.device, dtype=self.dtype)))

    @torch.inference_mode()
    def __call__(self, tokens, positions, valid, *, all_logits=False):
        model = self.model
        width = tokens.shape[1]
        start = self.length
        stop = start + width
        if stop > model.config["context_length"] or (self.capacity and stop > self.capacity):
            raise ValueError("Batch exceeds cache or context capacity")
        if valid.shape != (self.rows, stop) or positions.shape != tokens.shape:
            raise ValueError("Invalid batched token metadata")
        cosine = model.rope_cos[positions].to(self.dtype).unsqueeze(1)
        sine = model.rope_sin[positions].to(self.dtype).unsqueeze(1)

        def rotate(tensor):
            even, odd = tensor[..., 0::2], tensor[..., 1::2]
            return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), -1).flatten(-2)

        keys = torch.arange(stop, device=self.device)
        queries = torch.arange(start, stop, device=self.device)
        mask = valid[:, None, None, :] & (keys <= queries[:, None])
        # Inactive query rows can attend to themselves. Their KV entries stay masked
        # for every active query, and their outputs never enter sampling.
        mask = mask | ((~valid[:, None, start:stop, None]) & (keys == queries[:, None]))
        x = model.token_embedding(tokens)
        for index, block in enumerate(model.blocks):
            attn = block.attention
            normalized = block.norm1(x)
            dims = (self.rows, width, attn.num_heads, attn.head_dim)
            q = rotate(attn.q_proj(normalized).reshape(dims).transpose(1, 2))
            k = rotate(attn.k_proj(normalized).reshape(dims).transpose(1, 2))
            v = attn.v_proj(normalized).reshape(dims).transpose(1, 2)
            if self.capacity:
                key, value = self.cache[index]
                key[:, :, start:stop, :] = k
                value[:, :, start:stop, :] = v
                k, v = key[:, :, :stop, :], value[:, :, :stop, :]
            attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0)
            x = x + attn.out_proj(attn_output.transpose(1, 2).reshape_as(x))
            x = x + block.ffn(block.norm2(x))
        if self.capacity:
            self.length = stop
        return model.lm_head(model.final_norm(x if all_logits else x[:, -1:]))


def padded(prompts, device):
    width = max(map(len, prompts))
    padding = [width - len(prompt) for prompt in prompts]
    tokens = torch.tensor([[0] * p + list(ids) for p, ids in zip(padding, prompts)], device=device)
    valid = torch.arange(width, device=device)[None, :] >= torch.tensor(padding, device=device)[:, None]
    positions = (valid.cumsum(1) - 1).clamp_min(0)
    return tokens, positions, valid


def reason_after(row, token, settings, tokenizer):
    if token in settings.get("custom_stop_tokens", ()):
        return "stop_token"
    strings = settings.get("custom_stop_strings", ())
    roles = settings.get("role_delimiter_stopping", False)
    sentence_threshold = settings.get("sentence_repetition_threshold", 0)
    soft = settings.get("soft_stop_tokens") or row.budget
    text = tokenizer.decode(row.generated) if strings or roles or sentence_threshold or len(row.generated) >= soft else ""
    if strings or roles:
        _, match = detect_generation_stop(text, tuple(strings), role_stopping=roles)
        if match:
            return "stop_sequence"
    if settings.get("repetition_guard", True) and (
        (settings.get("short_cycle_detection", False) and detect_short_repetition(row.generated))
        or detect_repetition(row.generated, repeats=settings.get("repetition_threshold", 3))
        or (sentence_threshold and repeated_sentences(text) >= sentence_threshold)
    ):
        return "repetition"
    if soft <= len(row.generated) < row.budget and detect_sentence_boundary(text):
        return "sentence_boundary"
    if len(row.generated) == row.budget:
        return "max_tokens"
    return None


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts, settings, seeds, *, budgets=None, deadline=float("inf")):
    check_settings(settings)
    device = model.token_embedding.weight.device
    limit = min(model.config["context_length"], settings.get("effective_context", model.config["context_length"]))
    if not prompts or len(prompts) != len(seeds):
        raise ValueError("Missing prompts or mismatched seeds")
    if any(not prompt or len(prompt) >= limit or 0 in prompt for prompt in prompts):
        raise ValueError("Empty, oversized or reserved-EOS prompt")
    budget_list = budgets if budgets is not None else [settings.get("max_new_tokens", 96)] * len(prompts)
    if len(budget_list) != len(prompts) or any(type(b) is not int or b < 1 for b in budget_list):
        raise ValueError("Invalid per-row budgets")
    rows = [Row(list(p), b, s) for p, b, s in zip(prompts, budget_list, seeds)]
    width = max(map(len, prompts))
    cache = settings.get("kv_cache_enabled", True)
    # Physical width can exceed the longest logical row when budgets differ.
    physical_limit = model.config["context_length"]
    if width + max(min(r.budget, limit - len(r.prompt)) for r in rows) - 1 > physical_limit:
        if len(rows) > 1:
            raise ValueError("Bucket near-context requests separately")
    capacity = min(physical_limit, width + max(budget_list)) if cache else None
    rngs = [torch.Generator(device="cpu").manual_seed(row.seed) for row in rows]
    adaptive_settings = settings.get("adaptive_repetition", {})
    adaptive = AdaptiveRepetition(**adaptive_settings) if adaptive_settings else None
    defaults = {"temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.12}
    sample = defaults | {k: v for k, v in settings.items() if k in SAMPLER_KEYS}
    penalties = [adaptive.base if adaptive else sample["repetition_penalty"]] * len(rows)
    forced = settings.get("forced_token_ids", ())
    if len(forced) > min(budget_list):
        raise ValueError("Forced output exceeds budget")
    tokens, positions, valid = padded(prompts, device)
    forward = BatchForward(model, len(rows), capacity)
    physical = logical = steps = forward_flops = 0
    sampling_seconds = 0
    decode_times = []
    first_forward = None
    started = time.monotonic()
    layers = len(model.blocks)
    d = model.config["d_model"]
    v = model.config["vocab_size"]
    matrix = sum(p.numel() for name, p in model.named_parameters()
                 if p.ndim == 2 and ".weight" in name and name not in {"token_embedding.weight", "lm_head.weight"})
    for step in range(max(budget_list)):
        step_started = time.monotonic()
        active = [i for i, row in enumerate(rows) if row.reason is None]
        for i in active:
            row = rows[i]
            if len(row.prompt) + step >= limit:
                row.reason = "context_limit"
            elif step_started >= deadline:
                row.reason = "time_limit"
        active = [i for i in active if rows[i].reason is None]
        if not active:
            break
        step_logits = forward(tokens, positions, valid)[:, -1].float().cpu()
        if not torch.isfinite(step_logits[active]).all():
            raise ValueError("Nonfinite batch logits")
        if step == 0:
            first_forward = time.monotonic() - step_started
        physical += tokens.numel()
        logical += sum(len(rows[i].prompt) + step if not cache or step == 0 else 1 for i in active)
        query = tokens.shape[1]
        key = valid.shape[1]
        pairs = query * (query + 1) // 2 if query == key else query * key
        forward_flops += 2 * matrix * tokens.numel() + 4 * layers * d * pairs * len(rows) + 2 * v * d * len(rows)
        steps += 1
        sampling_start = time.monotonic()
        raw_logp = step_logits.log_softmax(-1)
        raw_entropy = (-raw_logp * raw_logp.exp()).sum(-1)
        next_ids = [0] * len(rows)
        feed = [False] * len(rows)
        for i in active:
            row = rows[i]
            history = row.generated if settings.get("repetition_scope", "generated") == "generated" else row.prompt + row.generated
            if adaptive:
                penalties[i], _ = adaptive.adjust(penalties[i], row.generated)
            suppress = bool(settings.get("eos_suppression") and step < 2 and not tokenizer.decode(row.generated).strip())
            mandatory = step < settings.get("min_new_tokens", 0)
            selected = sample_next(step_logits[i], rngs[i], recent_ids=history,
                                   suppress_eos=suppress or mandatory, strict_eos_mask=mandatory,
                                   forced_id=forced[step] if step < len(forced) else None,
                                   **(sample | {"repetition_penalty": penalties[i]}))
            row.times.append(time.monotonic() - started)
            if selected == 0 and settings.get("eos_stopping", True):
                row.reason = "eos"
                row.eos_event = "forced" if step < len(forced) else "natural"
                continue
            row.generated.append(selected)
            row.logps.append(float(raw_logp[i, selected]))
            row.entropies.append(float(raw_entropy[i]))
            row.reason = reason_after(row, selected, settings, tokenizer)
            next_ids[i] = selected
            feed[i] = row.reason is None
        sampling_seconds += time.monotonic() - sampling_start
        if step:
            decode_times.append(time.monotonic() - step_started)
        next_column = torch.tensor(next_ids, device=device)[:, None]
        valid = torch.cat((valid, torch.tensor(feed, device=device)[:, None]), dim=1)
        pos = (valid.sum(1, keepdim=True) - 1).clamp_min(0)
        tokens = next_column if cache else torch.cat((tokens, next_column), dim=1)
        positions = pos if cache else torch.cat((positions, pos), dim=1)
    elapsed = time.monotonic() - started
    return rows, {"seconds": elapsed, "prefill_seconds": first_forward, "sampling_seconds": sampling_seconds,
                  "decode_step_seconds": decode_times, "physical_tokens": physical, "logical_tokens": logical,
                  "padding_or_inactive_tokens": physical - logical, "forward_batches": steps,
                  "analytic_forward_flops": forward_flops, "batch": len(rows), "cache": cache,
                  "kv_capacity": capacity, "kv_bytes": (2 * layers * d * len(rows) * capacity *
                                                         model.token_embedding.weight.element_size()) if capacity else 0}


def native_reference(model, tokenizer, prompt, settings, seed=42, budget=None):
    """The actual deployment engine with its canonical sampling/stopping options."""
    kwargs = {k: v for k, v in settings.items() if k in SAMPLER_KEYS}
    for key in ("repetition_scope", "repetition_guard", "repetition_threshold", "short_cycle_detection",
                "sentence_repetition_threshold", "min_new_tokens", "eos_stopping", "soft_stop_tokens"):
        if key in settings:
            kwargs[key] = settings[key]
    if settings.get("adaptive_repetition"):
        kwargs["adaptive"] = AdaptiveRepetition(**settings["adaptive_repetition"])
    for source, target in (("custom_stop_tokens", "stop_token_ids"), ("custom_stop_strings", "stop_sequences"),
                           ("role_delimiter_stopping", "role_stopping"), ("forced_token_ids", "forced_ids"),
                           ("eos_suppression", "initial_eos_suppression")):
        if source in settings:
            kwargs[target] = settings[source]
    device = str(model.token_embedding.weight.device)
    cached = settings.get("kv_cache_enabled", True)
    return generate_ids(model, prompt, tokenizer=tokenizer, device=device, seed=seed, use_optimized=True,
                        context_length=settings.get("effective_context", model.config["context_length"]),
                        kv_cache_enabled=cached, max_new_tokens=budget or settings.get("max_new_tokens", 96),
                        vocab_size=model.config["vocab_size"], **kwargs)


def agreement(left, right):
    left, right = left.detach().float().cpu(), right.detach().float().cpu()
    difference = (left - right).abs()
    p, q = left.softmax(-1), right.softmax(-1)
    top = left.topk(2, dim=-1)
    return {"finite": bool(torch.isfinite(left).all() and torch.isfinite(right).all()),
            "max_error": float(difference.max()), "mean_error": float(difference.mean()),
            "max_total_variation": float((p - q).abs().sum(-1).max() / 2),
            "top_token_agreement": float((top.indices[..., 0] == right.argmax(-1)).float().mean()),
            "min_reference_top_margin": float((top.values[..., 0] - top.values[..., 1]).min())}
