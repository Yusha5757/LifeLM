"""Runtime CUDA reference gate with an independently generated real CPU receipt."""
import json

import torch

from .assets import APPROVED, ROOT, load
from .data import read
from .generation import BatchForward, agreement, generate_batch, native_reference, padded

GOLD_SETTINGS = {"effective_context": 2048, "temperature": 0.0, "top_p": 1.0,
                 "repetition_penalty": 1.12, "max_new_tokens": 6, "repetition_guard": True}
TOLERANCES = {
    "cpu_cross_device": {"max_error": .015, "mean_error": .002, "max_total_variation": .004},
    "same_fp32": {"max_error": .006, "mean_error": .0006, "max_total_variation": .002},
    "fp16": {"max_error": .4, "mean_error": .09, "max_total_variation": .10},
}


def passes(metrics, kind):
    return metrics["finite"] and all(metrics[k] <= v for k, v in TOLERANCES[kind].items())


def token_rows(tokenizer):
    return [tokenizer.encode(prompt, add_special_tokens=False).ids for prompt in read()["golden_text"]]


@torch.inference_mode()
def write_golden(asset_root):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model, tokenizer = load(asset_root, "final")
    inputs = token_rows(tokenizer)
    output = []
    for ids in inputs:
        tensor = torch.tensor([ids])
        logits = model(tensor, last_token_only=True)[0, 0]
        greedy, reason = native_reference(model, tokenizer, ids, GOLD_SETTINGS)
        output.append({"input_ids": ids, "logits": logits.tolist(), "generated": greedy, "stop": reason})
    path = ROOT / "golden_cpu.json"
    path.write_text(json.dumps({"checkpoint": APPROVED["final"][1], "torch": torch.__version__,
                                "generation_settings": GOLD_SETTINGS, "rows": output}, allow_nan=False) + "\n")
    return path


@torch.inference_mode()
def verify(model, tokenizer, precision="fp32"):
    device = model.token_embedding.weight.device
    oracle = json.loads((ROOT / "golden_cpu.json").read_text())
    if oracle["checkpoint"] != APPROVED["final"][1]:
        raise ValueError("Unexpected golden reference checkpoint")
    prompts = token_rows(tokenizer)
    if prompts != [row["input_ids"] for row in oracle["rows"]]:
        raise ValueError("CPU reference tokenizer mismatch")
    expected = torch.tensor([row["logits"] for row in oracle["rows"]])
    sequential = torch.stack([model(torch.tensor([ids], device=device), last_token_only=True)[0, 0]
                              for ids in prompts])
    cross = agreement(expected, sequential)
    field = "fp16" if precision == "fp16" else "cpu_cross_device"
    same = "fp16" if precision == "fp16" else "same_fp32"
    result = {"device": str(device), "precision": precision, "cross_device_prefill": cross,
              "tolerances": TOLERANCES, "failed_cases": []}
    if not passes(cross, field):
        return result | {"mode": "disabled", "failed_cases": ["CPU reference logits"]}
    try:
        t, p, mask = padded(prompts, device)
        batched = BatchForward(model, len(prompts), t.shape[1] + 8)
        prefill = batched(t, p, mask)[:, -1]
        prefill_compare = agreement(sequential, prefill)
        token = prefill.argmax(-1)[:, None]
        decode_mask = torch.cat((mask, torch.ones_like(token, dtype=torch.bool)), dim=1)
        cached = batched(token, mask.sum(1, keepdim=True), decode_mask)[:, -1]
        extended = [ids + [k] for ids, k in zip(prompts, token[:, 0].tolist())]
        t, p, m = padded(extended, device)
        uncached = BatchForward(model, len(prompts))(t, p, m)[:, -1]
        cache_compare = agreement(uncached, cached)
        result.update(batch_prefill=prefill_compare, batch_decode=cache_compare)
        raw_cache = []
        for ids in prompts:
            base = torch.tensor([ids], device=device)
            warm_logits, cache = model(base[:, :-1], use_cache=True, last_token_only=True)
            last, _ = model(base[:, -1:], use_cache=True, last_token_only=True, kv_cache=cache)
            raw_cache.append(last[0, 0])
        result["native_cache"] = agreement(sequential, torch.stack(raw_cache))
    except (RuntimeError, ValueError) as error:
        result["failed_cases"].append(f"Batch or cache exception: {type(error).__name__}: {error}")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    greedy = []
    try:
        greedy = [native_reference(model, tokenizer, ids, GOLD_SETTINGS) for ids in prompts]
        result["native_greedy_cpu_token_agreement"] = sum(ids == row["generated"] for (ids, _), row in zip(greedy, oracle["rows"])) / len(prompts)
        result["native_cpu_stop_agreement"] = sum(stop == row["stop"] for (_, stop), row in zip(greedy, oracle["rows"])) / len(prompts)
        result["native_greedy_differences"] = [
            {"row": i, "cpu_ids": row["generated"], "device_ids": ids, "cpu_stop": row["stop"], "device_stop": stop}
            for i, ((ids, stop), row) in enumerate(zip(greedy, oracle["rows"]))
            if (ids, stop) != (row["generated"], row["stop"])]
        if not passes(result.get("native_cache", {"finite": False}), same) or (precision == "fp32" and result["native_greedy_differences"]):
            return result | {"mode": "forward_only", "failed_cases": result["failed_cases"] + ["Native cache or greedy CPU parity"]}
    except (RuntimeError, ValueError) as error:
        return result | {"mode": "forward_only", "failed_cases": result["failed_cases"] + [str(error)]}
    if not all(passes(result.get(key, {"finite": False}), same) for key in ("batch_prefill", "batch_decode")):
        return result | {"mode": "sequential", "failed_cases": result["failed_cases"] + ["Batch logit tolerances"]}

    if precision == "fp32" and (result["batch_prefill"]["top_token_agreement"] != 1
                                 or result["batch_decode"]["top_token_agreement"] != 1):
        return result | {"mode": "sequential", "failed_cases": ["Batch top-token agreement"]}
    variants = (GOLD_SETTINGS,
                GOLD_SETTINGS | {"temperature": .6, "top_k": 20, "no_repeat_ngram_size": 3,
                                 "repetition_scope": "full_context", "min_new_tokens": 3},
                GOLD_SETTINGS | {"eos_logit_bias": 4.0, "custom_stop_tokens": [16], "short_cycle_detection": True})
    seeds = [42 + i for i in range(len(prompts))]
    cases = []
    for index, settings in enumerate(variants):
        budgets = [2, 6, 4, 5] if index else [6] * len(prompts)
        summarize = lambda rows: [(r.generated, r.reason) for r in rows]
        try:
            singles = [summarize(generate_batch(model, tokenizer, [ids], settings, [s], budgets=[b])[0])[0]
                       for ids, s, b in zip(prompts, seeds, budgets)]
            if index == 0 and singles != greedy:
                result["failed_cases"].append("Native versus one-row batch")
            cache_rows = summarize(generate_batch(model, tokenizer, prompts, settings, seeds, budgets=budgets)[0])
            reverse = summarize(generate_batch(model, tokenizer, prompts[::-1], settings, seeds[::-1], budgets=budgets[::-1])[0])[::-1]
            plain = summarize(generate_batch(model, tokenizer, prompts, settings | {"kv_cache_enabled": False},
                                              seeds, budgets=budgets)[0])
            for name, observed in (("cache", cache_rows), ("reverse", reverse), ("uncached", plain)):
                cases.extend({"variant": index, "mode": name, "row": n, "tokens_match": a[0] == b[0],
                              "stop_match": a[1] == b[1], **({"reference": a, "observed": b} if a != b else {})}
                             for n, (a, b) in enumerate(zip(singles, observed)))
        except (RuntimeError, ValueError) as error:
            result["failed_cases"].append(f"Generation parity exception: {error}")
    result["generation_cases"] = cases
    if any(not (c["tokens_match"] and c["stop_match"]) for c in cases):
        result["failed_cases"].append("Batch-invariant generation")
    return result | {"mode": "sequential" if result["failed_cases"] else "batched"}
