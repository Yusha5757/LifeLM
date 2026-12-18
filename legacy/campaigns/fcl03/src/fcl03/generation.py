"""Cached, dependency-free generation and exact health metrics."""

from __future__ import annotations

import re
import statistics
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

ROLE_ECHO = re.compile(r"(^|\n)\s*(user|assistant|system|question|answer)\s*:", re.I)


@dataclass
class Generation:
    prompt_ids: list[int]
    prefix_ids: list[int]
    generated_ids: list[int]       # continuation only (includes EOS if emitted)
    terminated: bool               # EOS emitted
    max_new_tokens: int
    stop: str | None = None

    @property
    def answer_ids(self) -> list[int]:
        ids = list(self.generated_ids)
        if ids and ids[-1] == 0:
            ids = ids[:-1]
        return ids

    def text(self, tokenizer) -> str:
        return tokenizer.decode(self.answer_ids)


@torch.no_grad()
def generate(model, prompt_ids: list[int], max_new_tokens: int, eos_id: int = 0,
             temperature: float = 0.0, top_p: float = 1.0,
             generator: torch.Generator | None = None,
             forced_prefix: list[int] | None = None,
             context_limit: int | None = None, *, deadline=None,
             historical_repetition_stop=False) -> Generation:
    if not prompt_ids or eos_id in prompt_ids or eos_id in (forced_prefix or []):
        raise ValueError("prompt must be nonempty and contain no EOS")
    model.eval()
    device = next(model.parameters()).device
    limit = context_limit or model.config["context_length"]
    prefix = list(forced_prefix or [])
    seq = list(prompt_ids)
    if len(seq) + len(prefix) >= limit:
        raise ValueError("prompt plus forced prefix exceeds context")
    if prefix:
        seq.extend(prefix)
    input_ids = torch.tensor([seq], dtype=torch.long, device=device)
    logits, cache = model(input_ids, use_cache=True, kv_cache=None)
    generated: list[int] = []
    terminated = False
    stop = "max_tokens"
    for index in range(max_new_tokens):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Generation time budget reached")
        next_logits = logits[0, -1].float()
        if temperature <= 0.0:
            token = int(torch.argmax(next_logits).item())
        else:
            probs = F.softmax(next_logits / temperature, dim=-1)
            if top_p < 1.0:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                cutoff = cumulative > top_p
                cutoff[..., 1:] = cutoff[..., :-1].clone()
                cutoff[..., 0] = False
                sorted_probs[cutoff] = 0.0
                probs = torch.zeros_like(probs).scatter_(0, sorted_indices, sorted_probs)
                probs = probs / probs.sum()
            token = int(torch.multinomial(probs, 1, generator=generator).item())
        generated.append(token)
        if token == eos_id:
            terminated = True
            stop = "eos"
            break
        if historical_repetition_stop and repeated_tail(generated, 8, 32):
            stop = "repetition"
            break
        if len(seq) + 1 >= limit:
            stop = "context"
            break
        if index + 1 == max_new_tokens:
            break
        step = torch.tensor([[token]], dtype=torch.long, device=device)
        logits, cache = model(step, use_cache=True, kv_cache=cache)
        seq.append(token)
    return Generation(prompt_ids=list(prompt_ids), prefix_ids=prefix,
                      generated_ids=generated, terminated=terminated,
                      max_new_tokens=max_new_tokens, stop=stop)


@torch.no_grad()
def generate_uncached(model, prompt_ids: list[int], max_new_tokens: int, eos_id: int = 0,
                      forced_prefix: list[int] | None = None,
                      context_limit: int | None = None) -> Generation:
    """Reference greedy path used only for parity tests."""
    model.eval()
    device = next(model.parameters()).device
    limit = context_limit or model.config["context_length"]
    seq = list(prompt_ids) + list(forced_prefix or [])
    if not seq or eos_id in seq:
        raise ValueError("prompt must be nonempty and contain no EOS")
    generated: list[int] = []
    terminated = False
    for _ in range(max_new_tokens):
        if len(seq) >= limit:
            break
        input_ids = torch.tensor([seq], dtype=torch.long, device=device)
        logits = model(input_ids)
        token = int(torch.argmax(logits[0, -1].float()).item())
        generated.append(token)
        if token == eos_id:
            terminated = True
            break
        seq.append(token)
    return Generation(prompt_ids=list(prompt_ids), prefix_ids=list(forced_prefix or []),
                      generated_ids=generated, terminated=terminated,
                      max_new_tokens=max_new_tokens)


def repeated_tail(ids, min_span=1, max_span=32):
    """Return the span of three identical trailing cycles."""
    return next((span for span in range(min_span, min(max_span, len(ids) // 3) + 1)
                 if ids[-3 * span:-2 * span] == ids[-2 * span:-span] == ids[-span:]), None)


def content_length(ids):
    """Keep one copy of the terminal phrase and remove redundant cycles."""
    span = repeated_tail(ids)
    if span is None:
        return len(ids)
    end = len(ids)
    pattern = ids[-span:]
    while end >= 2 * span and ids[end - 2 * span:end - span] == pattern:
        end -= span
    return end


def repeated_4gram_rate(token_ids: list[int]) -> float:
    ids = [int(t) for t in token_ids if t != 0]
    if len(ids) < 4:
        return 0.0
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    counts: dict[tuple, int] = {}
    for gram in grams:
        counts[gram] = counts.get(gram, 0) + 1
    repeated = sum(1 for gram in grams if counts[gram] > 1)
    return repeated / len(grams)


def role_marker_echo(text: str) -> bool:
    return bool(ROLE_ECHO.search(text))


def summarize_generations(generations: list[Generation], tokenizer,
                          references: list[list[int]] | None = None,
                          substantive: list[bool] | None = None) -> dict:
    lengths = []
    raw_lengths = []
    terminated = []
    repeat = []
    echo = []
    cap_hit = []
    first_correct = []
    for i, gen in enumerate(generations):
        answer = gen.answer_ids
        raw_lengths.append(len(gen.generated_ids))
        lengths.append(content_length(answer))
        terminated.append(bool(gen.terminated))
        repeat.append(repeated_4gram_rate(answer))
        echo.append(role_marker_echo(gen.text(tokenizer)))
        cap_hit.append((not gen.terminated) and len(answer) >= gen.max_new_tokens)
        if references is not None and references[i]:
            first_correct.append(bool(answer) and answer[0] == references[i][0])
    premature = []
    if substantive is not None:
        for i, gen in enumerate(generations):
            premature.append(bool(substantive[i] and gen.terminated and lengths[i] <= 2))
    return {
        "n": len(generations),
        "mean_answer_tokens": sum(lengths) / max(1, len(lengths)),
        "median_answer_tokens": float(statistics.median(lengths)) if lengths else 0.0,
        "eos_rate": sum(terminated) / max(1, len(terminated)),
        "repeat4": sum(repeat) / max(1, len(repeat)),
        "role_echo_rate": sum(echo) / max(1, len(echo)),
        "max_length_hit_rate": sum(cap_hit) / max(1, len(cap_hit)),
        "premature_eos": (sum(premature) / max(1, sum(substantive))) if premature else 0.0,
        "first_token_correct": (sum(first_correct) / max(1, len(first_correct))) if first_correct else 0.0,
        "answer_lengths": lengths,
        "raw_generated_tokens": raw_lengths,
        "per_prompt": [
            {"tokens": lengths[i], "terminated": terminated[i],
             "repeat4": repeat[i], "role_echo": echo[i], "cap_hit": cap_hit[i]}
            for i in range(len(generations))
        ],
    }
