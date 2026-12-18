"""Fixed-panel evaluation: teacher-forced CE, retention, free generation,
forced-prefix diagnostics, closed-loop conversation and deterministic checks.

All evaluation is gradient-free.  Rank 0 runs it while other ranks wait at an
explicit barrier; results are broadcast so every rank logs the same values.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .generation import content_length, generate, repeated_4gram_rate, summarize_generations
from .pack import Pack
from .serialization import encode_at_boundary, clean_message


def _module(model):
    return model.module if hasattr(model, "module") else model


@torch.no_grad()
def answer_ce(model, pack: Pack, device: torch.device, capabilities: list[str],
              max_examples: int | None = None, max_sequence: int = 1024,
              batch_size: int = 8, indices=None, deadline=None) -> dict:
    module = _module(model)
    module.eval()
    sums = {"answer_content": 0.0, "first_token": 0.0, "pos_2_8": 0.0,
            "pos_9_16": 0.0, "pos_17_32": 0.0, "pos_33_plus": 0.0,
            "continuation": 0.0, "eos": 0.0,
            "nonterminal_eos_probability": 0.0}
    counts = {key: 0 for key in sums}
    capability_sums = {name: 0.0 for name in capabilities}
    capability_counts = {name: 0 for name in capabilities}
    per_example = []
    ranks, eos_top = [], []
    indices = list(range(len(pack))) if indices is None else list(indices)
    if max_examples is not None:
        indices = indices[:max_examples]
    for start in range(0, len(indices), batch_size):
        check_deadline(deadline)
        batch_indices = indices[start:start + batch_size]
        sequences, starts, kept_indices = [], [], []
        for index in batch_indices:
            ids, boundary = pack.sequence_and_boundary(index)
            if len(ids) > max_sequence:
                continue
            sequences.append(ids.tolist())
            starts.append(boundary)
            kept_indices.append(index)
        if not sequences:
            continue
        max_len = max(len(s) for s in sequences)
        input_ids = torch.zeros((len(sequences), max_len), dtype=torch.long, device=device)
        for row, seq in enumerate(sequences):
            input_ids[row, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        logits = module(input_ids)[:, :-1, :].float()
        targets = input_ids[:, 1:]
        for row, (seq, boundary) in enumerate(zip(sequences, starts)):
            length = len(seq)
            answer_len = length - 1 - boundary
            positions = slice(boundary - 1, length - 1)
            row_logits = logits[row, positions]
            row_targets = targets[row, positions]
            ce = F.cross_entropy(row_logits, row_targets, reduction="none")
            content = ce[:answer_len]
            eos = ce[answer_len]
            cap = capabilities[int(pack.capability[kept_indices[row]])]
            sums["answer_content"] += float(content.sum())
            counts["answer_content"] += int(content.numel())
            capability_sums[cap] += float(content[1:].sum())
            capability_counts[cap] += int(content[1:].numel())
            if content.numel():
                sums["first_token"] += float(content[0])
                counts["first_token"] += 1
                sums["pos_2_8"] += float(content[1:8].sum())
                counts["pos_2_8"] += int(content[1:8].numel())
                sums["pos_9_16"] += float(content[8:16].sum())
                counts["pos_9_16"] += int(content[8:16].numel())
                for name, band in (("pos_17_32", content[16:32]),
                                   ("pos_33_plus", content[32:]), ("continuation", content[1:])):
                    sums[name] += float(band.sum())
                    counts[name] += int(band.numel())
                ranks.append(int((row_logits[0] > row_logits[0, row_targets[0]]).sum()) + 1)
                probs = torch.softmax(row_logits[1:answer_len - 1], dim=-1)[:, 0]
                sums["nonterminal_eos_probability"] += float(probs.sum())
                counts["nonterminal_eos_probability"] += int(probs.numel())
            eos_top.append(int(row_logits[-1].argmax()) == 0)
            sums["eos"] += float(eos)
            counts["eos"] += 1
            per_example.append({
                "index": int(kept_indices[row]),
                "capability": cap,
                "answer_tokens": int(answer_len),
                "answer_ce": float(content.mean()) if content.numel() else None,
                "eos_ce": float(eos),
            })
    means = {key: (sums[key] / counts[key] if counts[key] else None) for key in sums}
    capability = {name: (capability_sums[name] / capability_counts[name]
                         if capability_counts[name] else None) for name in capabilities}
    return {
        "examples": len(per_example),
        "answer_content_ce": means["answer_content"],
        "first_token_ce": means["first_token"],
        "pos_2_8_ce": means["pos_2_8"],
        "pos_9_16_ce": means["pos_9_16"],
        "pos_17_32_ce": means["pos_17_32"],
        "pos_33_plus_ce": means["pos_33_plus"],
        "continuation_ce": means["continuation"],
        "first_token_top1": sum(rank == 1 for rank in ranks) / len(ranks) if ranks else None,
        "first_token_median_rank": float(np.median(ranks)) if ranks else None,
        "eos_rank1_rate": sum(eos_top) / len(eos_top) if eos_top else None,
        "eos_ce": means["eos"],
        "nonterminal_eos_probability": means["nonterminal_eos_probability"],
        "capability_ce": capability,
        "sums": sums,
        "counts": counts,
        "capability_counts": capability_counts,
        "per_example": per_example,
    }


@torch.no_grad()
def retention_ce(model, retention: dict[str, np.ndarray], device: torch.device, deadline=None) -> dict:
    module = _module(model)
    module.eval()
    out = {}
    for domain, windows in retention.items():
        total, count = 0.0, 0
        window_ce = []
        partitions = windows if isinstance(windows, tuple) else (windows,)
        for partition in partitions:
            for start in range(0, len(partition), 4):
                check_deadline(deadline)
                ids = torch.tensor(partition[start:start + 4], dtype=torch.long, device=device)
                logits = module(ids[:, :-1]).float()
                targets = ids[:, 1:]
                losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                         targets.reshape(-1), reduction="none").reshape_as(targets)
                window_ce.extend(losses.mean(dim=1).tolist())
                total += float(losses.sum())
                count += int(targets.numel())
        if not count:
            raise ValueError(f"Empty retention panel: {domain}")
        if not math.isfinite(total):
            raise FloatingPointError(f"Nonfinite retention: {domain}")
        out[domain] = {"ce": total / count, "tokens": count, "window_ce": window_ce}
    return out


def retention_drift(current: dict, baseline: dict) -> dict:
    return {domain: current[domain]["ce"] - baseline[domain]["ce"] for domain in current}


def check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Evaluation time budget reached")


def _panel_rows(path: Path) -> list[dict]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _prompt_ids(tokenizer, row: dict) -> tuple[list[int], int]:
    turns = [(t[0], t[1]) for t in row.get("turns", [])]
    user = row.get("user")
    if user is None:
        raise ValueError("generation row lacks a user message")
    full, boundary = encode_at_boundary(tokenizer, row.get("prompt") or _prompt_text(turns, user),
                                       row["reference"])
    return full[:boundary], boundary


def _prompt_text(turns, user):
    from .serialization import render_turn
    lines = [render_turn(role, text) for role, text in turns]
    lines.append(f"User: {user}")
    lines.append("Assistant:")
    return "\n".join(lines)


def _decode_clean(tokenizer, ids: list[int]) -> str:
    text = tokenizer.decode([int(t) for t in ids])
    return text.strip()


def evaluate_generation(model, tokenizer, panel_path: Path, device, max_new_tokens: int,
                        seed: int = 1234, *, deadline=None) -> dict:
    module = _module(model)
    module.eval()
    rows = _panel_rows(panel_path)
    generations = []
    references = []
    substantive = []
    raw = []
    for row in rows:
        prompt_ids, _ = _prompt_ids(tokenizer, row)
        reference_ids = tokenizer.encode(" " + row.get("reference", "")).ids
        gen = generate(module, prompt_ids, max_new_tokens, eos_id=0,
                       temperature=0.0, context_limit=module.config["context_length"], deadline=deadline)
        generations.append(gen)
        references.append(reference_ids)
        substantive.append(len(reference_ids) >= 8)
        raw.append({
            "id": row.get("id"), "capability": row.get("capability"),
            "prompt": row.get("prompt") or _prompt_text(row.get("turns", []), row["user"]),
            "reference": row.get("reference"),
            "generated_ids": gen.generated_ids,
            "answer_ids": gen.answer_ids,
            "terminated": gen.terminated,
            "contrast_family": row.get("contrast_family"),
            "native_choice": row.get("native_choice", False),
            "decoded": _decode_clean(tokenizer, gen.answer_ids),
        })
    summary = summarize_generations(generations, tokenizer, references, substantive)
    summary["raw"] = raw
    return summary


def evaluate_deterministic(model, tokenizer, panel_path: Path, device,
                           max_new_tokens: int = 96, *, deadline=None) -> dict:
    module = _module(model)
    module.eval()
    results = []
    for row in _panel_rows(panel_path):
        prompt_ids = tokenizer.encode(_prompt_text([], row["user"])).ids
        gen = generate(module, prompt_ids, max_new_tokens, eos_id=0, deadline=deadline)
        text = _decode_clean(tokenizer, gen.answer_ids).lower()
        text = re.sub(r"\s+", " ", text)
        patterns = row.get("patterns") or []
        matched = [bool(re.search(pattern, text, re.I)) for pattern in patterns]
        ok = all(matched) if row.get("mode", "all") == "all" else any(matched)
        results.append({"id": row.get("id"), "prompt": row["user"], "decoded": text,
                        "patterns": patterns, "matched": matched, "passed": ok})
    return {"n": len(results), "passed": sum(r["passed"] for r in results),
            "accuracy": sum(r["passed"] for r in results) / len(results) if results else None,
            "results": results}


def evaluate_forced_prefix(model, tokenizer, panel_path: Path, device,
                           prefix_lengths: list[int], max_new_tokens: int = 64, *, deadline=None) -> dict:
    module = _module(model)
    module.eval()
    out = {}
    rows = _panel_rows(panel_path)
    for k in prefix_lengths:
        per_prompt = []
        for row in rows:
            prompt_ids, _ = _prompt_ids(tokenizer, row)
            ref_ids = tokenizer.encode(" " + row.get("reference", "")).ids
            prefix = ref_ids[:k]
            gen = generate(module, prompt_ids, max_new_tokens, eos_id=0,
                           forced_prefix=prefix, deadline=deadline)
            continuation = gen.answer_ids
            expected_next = ref_ids[k] if k < len(ref_ids) else None
            per_prompt.append({
                "id": row.get("id"),
                "prefix_ids": prefix,
                "continuation_ids": continuation,
                "continuation_text": _decode_clean(tokenizer, continuation),
                "first_token_correct": (bool(continuation) and expected_next is not None
                                        and continuation[0] == expected_next),
                "continuation_ratio": len(continuation) / max(1, len(ref_ids) - k),
                "reference_remaining": max(0, len(ref_ids) - k),
                "failed": (content_length(continuation) < min(8, len(ref_ids) - k)
                           or repeated_4gram_rate(continuation) > 0.30
                           or not continuation),
            })
        out[str(k)] = {
            "k": k,
            "first_token_correct": sum(1 for r in per_prompt if r["first_token_correct"]),
            "prompts": len(per_prompt),
            "fail_rate": sum(r["failed"] for r in per_prompt) / max(1, len(per_prompt)),
            "mean_continuation_ratio": sum(r["continuation_ratio"] for r in per_prompt) / max(1, len(per_prompt)),
            "per_prompt": per_prompt,
        }
    return out


def evaluate_closed_loop(model, tokenizer, panel_path: Path, device,
                         max_new_tokens: int = 64, *, deadline=None) -> dict:
    module = _module(model)
    module.eval()
    conversations = []
    for row in _panel_rows(panel_path):
        history = []
        turns = []
        references = row.get("references", [None] * len(row["users"]))
        for user, reference in zip(row["users"], references, strict=True):
            prompt = _prompt_text(history, user)
            prompt_ids = tokenizer.encode(prompt).ids
            gen = generate(module, prompt_ids, max_new_tokens, eos_id=0, deadline=deadline)
            answer_text = _decode_clean(tokenizer, gen.answer_ids)
            turns.append({"user": user, "prompt": prompt, "answer": answer_text, "reference": reference,
                          "generated_ids": gen.generated_ids,
                          "terminated": gen.terminated})
            history.append(("user", user))
            history.append(("assistant", answer_text))
        conversations.append({"id": row.get("id"), "turns": turns,
                              "all_terminated": all(t["terminated"] for t in turns)})
    return {"conversations": conversations,
            "termination_rate": sum(t["terminated"] for c in conversations for t in c["turns"])
            / max(1, sum(len(c["turns"]) for c in conversations))}
