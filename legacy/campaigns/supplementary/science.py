"""Sequence-level follow-ups over the frozen inference implementation."""
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import math
import re
import time

import torch

from campaign import assisted, causal
from campaign.assets import stable_id
from campaign.generation import agreement, generate_batch, sync
from campaign.metrics import objective, prefix_tokens
from campaign.scoring import ItemUnavailable
from campaign.search import BASELINE
from campaign.worker import generated


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False).ids


def device(model):
    return model.token_embedding.weight.device


def check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Supplementary worker reached its job deadline")


@torch.inference_mode()
def sequence(model, prefix, target):
    if not prefix or not target or len(prefix) + len(target) - 1 > model.config["context_length"]:
        raise ItemUnavailable("Invalid or above-context sequence")
    x = torch.tensor([prefix + target[:-1]], device=device(model))
    with model.lm_head.register_forward_pre_hook(lambda module, args: (args[0][:, len(prefix) - 1:],)):
        logits = model(x, use_precomputed_rope=True)[0].float()
    truth = torch.tensor(target, device=device(model))
    nll = -logits.log_softmax(-1).gather(1, truth[:, None])[:, 0]
    if not torch.isfinite(nll).all():
        raise ItemUnavailable("Nonfinite sequence score")
    greedy = logits.argmax(-1)
    return {"token_ids": target, "token_nll": nll.tolist(), "nll": float(nll.sum()),
            "top1": (greedy == truth).tolist(), "greedy_ids": greedy.tolist()}


def condition(model, tokenizer, prompt, target):
    prefix, labels = prefix_tokens(tokenizer, prompt, " " + target)
    return sequence(model, prefix, labels)


def calibration(model, tokenizer, items):
    """Independent prefix-only mean replacements, never target or test activations."""
    sums, counts = {}, defaultdict(int)
    with ExitStack() as hooks:
        for i, block in enumerate(model.blocks):
            for name, mod in (("head", block.attention.out_proj), ("gate", block.ffn.gate_proj),
                              ("value", block.ffn.up_proj)):
                def save(module, args, output=None, key=(i, name)):
                    data = args[0] if output is None else output
                    value = data.detach().float().reshape(-1, data.shape[-1])
                    sums[key] = sums.get(key, 0) + value.sum(0)
                    counts[key] += value.shape[0]
                h = mod.register_forward_pre_hook(save) if name == "head" else mod.register_forward_hook(save)
                hooks.callback(h.remove)
        with torch.inference_mode():
            for item in items:
                model(torch.tensor([encode(tokenizer, item["prompt"])], device=device(model)),
                      use_precomputed_rope=True, last_token_only=True)
    return {k: sums[k] / counts[k] for k in sums}


def intervention(model, stack, spec, means):
    op = spec["op"]
    if op in {"head_zero", "head_mean", "pair"}:
        locations = spec.get("heads") or [[spec["layer"], spec["head"]]]
        by_layer = defaultdict(list)
        for i, h in locations:
            by_layer[i].append(h)
        for i, heads in by_layer.items():
            attn = model.blocks[i].attention
            def alter(module, args, heads=heads, i=i, attn=attn):
                raw = args[0]
                shaped = raw.clone().reshape(*raw.shape[:2], attn.num_heads, attn.head_dim)
                value = means[(i, "head")].to(raw).reshape(attn.num_heads, attn.head_dim)[heads] if op == "head_mean" else 0
                shaped[:, :, heads, :] = value
                return (shaped.reshape_as(raw),)
            stack.callback(attn.out_proj.register_forward_pre_hook(alter).remove)
        return
    block = model.blocks[spec["layer"]]
    if op == "block":
        hook = block.register_forward_hook(lambda module, args, result: args[0])
    elif op in {"attention", "mlp"}:
        module = block.attention if op == "attention" else block.ffn
        hook = module.register_forward_hook(lambda module, args, result: torch.zeros_like(result))
    elif op in {"gate_mean", "value_mean"}:
        which = op.split("_")[0]
        module = block.ffn.gate_proj if which == "gate" else block.ffn.up_proj
        hook = module.register_forward_hook(lambda _, args, result: means[(spec["layer"], which)].to(result).expand_as(result))
    else:
        raise ValueError(f"Unknown intervention: {op}")
    stack.callback(hook.remove)


@torch.inference_mode()
def perturb(model, tokenizer, items, specs, means, deadline):
    out = []
    for item in items:
        check_time(deadline)
        prefix, target = prefix_tokens(tokenizer, item["prompt"], " " + item["answer"])
        _, contrast = prefix_tokens(tokenizer, item["prompt"], " " + item["foil"])
        options = (target, contrast)
        baseline = [sequence(model, prefix, option) for option in options]
        for spec in specs:
            check_time(deadline)
            with ExitStack() as hooks:
                intervention(model, hooks, spec, means)
                changed = [sequence(model, prefix, option) for option in options]
            delta = changed[0]["nll"] - baseline[0]["nll"]
            shift = (changed[1]["nll"] - changed[0]["nll"]) - (baseline[1]["nll"] - baseline[0]["nll"])
            row = {"item_id": item["id"], "family": item["family"], **spec,
                   "baseline": baseline, "modified": changed, "delta_nll": delta,
                   "delta_per_token": delta / len(target), "margin_change": shift}
            if spec["op"] == "pair":
                parts = []
                for layer, head in spec["heads"]:
                    with ExitStack() as hooks:
                        intervention(model, hooks, {"op": "head_zero", "layer": layer, "head": head}, means)
                        parts.append(sequence(model, prefix, target)["nll"] - baseline[0]["nll"])
                row.update(single_delta_nll=parts, interaction_nll=delta - sum(parts))
            out.append(row)
        restored = sequence(model, prefix, target)
        if not math.isclose(restored["nll"], baseline[0]["nll"], rel_tol=1e-6, abs_tol=1e-5):
            raise RuntimeError("Intervention baseline did not restore")
    return out


@torch.inference_mode()
def patch(model, tokenizer, items, layers, deadline):
    rows = []
    for item in items:
        clean, labels = prefix_tokens(tokenizer, item["prompt"], " " + item["answer"])
        corrupt, _ = prefix_tokens(tokenizer, item["counterfactual"], " " + item["answer"])
        if len(clean) != len(corrupt) or clean == corrupt:
            rows.append({"item_id": item["id"], "status": "not_aligned", "clean_tokens": len(clean),
                         "corrupt_tokens": len(corrupt)})
            continue
        earlier = next(i for i, (a, b) in enumerate(zip(clean, corrupt)) if a != b)
        base = sequence(model, corrupt, labels)["nll"]
        for layer in layers:
            check_time(deadline)
            block = model.blocks[layer]
            donors = []
            for prefix in (clean, corrupt):
                with block.register_forward_hook(lambda mod, args, y: donors.append(y.detach().clone())):
                    observed = sequence(model, prefix, labels)
                if prefix == clean:
                    clean_loss = observed["nll"]
            trials = {}
            for name, donor, position in (("clean_last", donors[0], len(clean)-1),
                                          ("clean_evidence", donors[0], earlier),
                                          ("corrupt_sham", donors[1], len(clean)-1),
                                          ("untouched_position", donors[0], 0)):
                def replace(mod, args, y):
                    new = y.clone()
                    new[:, position] = donor[:, position]
                    return new
                with block.register_forward_hook(replace):
                    trials[name] = sequence(model, corrupt, labels)["nll"]
            if not math.isclose(trials["corrupt_sham"], base, abs_tol=1e-5, rel_tol=1e-6):
                raise RuntimeError("Sham patch changed the baseline")
            rows.append({"item_id": item["id"], "family": item["family"], "layer": layer, "evidence_index": earlier,
                         "target_tokens": len(labels), "clean_nll": clean_loss, "corrupt_nll": base,
                         "interventions": trials, "rescue_nll": base - trials["clean_last"]})
    return rows


@torch.inference_mode()
def contexts(model, tokenizer, cells, deadline):
    rows = []
    for cell in cells:
        check_time(deadline)
        story = " Notes were filed in the office across the hall. The printed pages had wide margins."
        filler = encode(tokenizer, story)
        evidence = encode(tokenizer, cell["evidence"])
        other = encode(tokenizer, cell["distractor"])
        question = encode(tokenizer, cell["query"])
        labels = encode(tokenizer, " " + cell["answer"])
        foil = encode(tokenizer, " " + cell["foil"])
        room = cell["length"] - len(question) - len(evidence) - (len(other) if other else 0)
        if room <= 0 or cell["length"] + max(len(labels), len(foil)) - 1 > model.config["context_length"]:
            rows.append({"item_id": cell["id"], "status": "above_context", "length": cell["length"]})
            continue
        slot = round(cell["position"] * room)
        gap = (filler * (1 + room // len(filler)))[:room]
        prefix = gap[:slot] + evidence + gap[slot:]
        if other:
            k = len(prefix) if cell["position"] < .5 else 1
            prefix = prefix[:k] + other + prefix[k:]
            if k <= slot:
                slot += len(other)
        prefix += question
        gold, counter = sequence(model, prefix, labels), sequence(model, prefix, foil)
        record = {"item_id": cell["id"], "family": cell["family"], "fixture": cell["fixture"],
                  "length": len(prefix), "position": cell["position"], "distractors": cell["distractors"],
                  "evidence_offset": slot, "answer": cell["answer"], "foil": cell["foil"], "gold": gold,
                  "foil_nll": counter["nll"], "margin": counter["nll"] / len(foil) - gold["nll"] / len(labels),
                  "prefix_sha256": hashlib.sha256(",".join(map(str, prefix)).encode()).hexdigest()}
        if cell["decode"]:
            settings = BASELINE | {"max_new_tokens": 12, "effective_context": model.config["context_length"]}
            decoded, _ = generate_batch(model, tokenizer, [prefix], settings, [cell["seed"]], deadline=deadline)
            text = tokenizer.decode(decoded[0].generated, skip_special_tokens=True)
            record.update(text=text, strict_correct=objective(text, cell["answer"], cell["kind"]),
                          answer_line_correct=objective(answer_line(text), cell["answer"], cell["kind"]),
                          stop=decoded[0].reason)
        rows.append(record)
    return rows


def answer_line(text):
    """An anchored answer label or whole answer. No search for the gold string."""
    match = re.search(r"(?im)^\s*(?:final answer|answer)\s*:\s*([^\r\n]+)\s*$", text.strip())
    return match[1].strip() if match else text.strip()


def tools(model, tokenizer, items, mode, deadline, seed, experiment_id=None):
    result = []
    settings = BASELINE | {"prompt_mode": "raw", "max_new_tokens": 32, "context_budget": 512}
    for arm in ("native", "calculator", "retrieval", "both"):
        augmented, receipts = [], {}
        for item in items:
            rendered, receipt = assisted.augment(item, arm)
            question = rendered + "\nFinal answer:"
            augmented.append(item | {"prompt": question})
            receipts[item["id"]] = receipt
        rows, _ = generated(model, tokenizer, {"items": augmented, "batch": 8, "seed": seed, "settings": settings,
                                             "id": experiment_id or stable_id([arm, seed, [i["id"] for i in items]])},
                            mode, deadline)
        by_id = {item["id"]: item for item in items}
        for row in rows:
            item = by_id[row["item_id"]]
            if "text" not in row:
                result.append({"item_id": item["id"], "arm": arm, "status": "unscorable", "reason": row.get("reason")})
                continue
            receipt = receipts[row["item_id"]]
            parsed = answer_line(row["text"])
            strict = objective(row["text"], item["answer"], item["kind"])
            result.append({"item_id": item["id"], "fixture": item["fixture"], "arm": arm, "seed": seed,
                           "text": row["text"], "reference": item["answer"], "strict_correct": strict,
                           "answer_line_correct": objective(parsed, item["answer"], item["kind"]),
                           "false_support": item["fixture"] != "supported" and bool(re.fullmatch(r"[+-]?\d+[.!]?", parsed)),
                           "receipt": receipt, "stop": row["stop"]})
            if arm == "both":
                calculator = next((e["receipt"].get("value") for e in receipt if e["status"] == "computed"), None)
                routed = calculator or "unknown"
                result.append({"item_id": item["id"], "fixture": item["fixture"], "arm": "deterministic_route",
                               "seed": seed, "text": routed, "reference": item["answer"],
                               "strict_correct": objective(routed, item["answer"], item["kind"]),
                               "answer_line_correct": objective(routed, item["answer"], item["kind"]),
                               "false_support": item["fixture"] != "supported" and calculator is not None,
                               "receipt": receipt, "stop": "tool_route"})
    return result


@torch.inference_mode()
def representation(model, tokenizer, items, deadline):
    rows, matrix = [], []
    for item in items:
        check_time(deadline)
        prefix, target = prefix_tokens(tokenizer, item["prompt"], " " + item["answer"])
        x = torch.tensor([prefix + target[:-1]], device=device(model))
        hidden = model.token_embedding(x)
        target_t = torch.tensor(target, device=device(model))
        signatures = [hidden[:, :len(prefix)].mean(1).flatten().float()]
        for layer, block in enumerate(model.blocks):
            hidden = block(hidden, rope_tables=(model.rope_cos, model.rope_sin))
            signatures.append(hidden[:, :len(prefix)].mean(1).flatten().float())
            logits = model.lm_head(model.final_norm(hidden[:, len(prefix)-1:]))[0].float()
            rank = (logits > logits.gather(1, target_t[:, None])).sum(1) + 1
            rows.append({"item_id": item["id"], "family": item["family"], "layer": layer,
                         "target_ranks": rank.tolist(), "target_probability": logits.softmax(-1).gather(1, target_t[:, None]).flatten().tolist()})
        matrix.append(torch.stack(signatures))
    reps = torch.stack(matrix).transpose(0, 1)
    reps = reps - reps.mean(dim=1, keepdim=True)
    grams = reps @ reps.transpose(1, 2)
    flat = torch.nn.functional.normalize(grams.flatten(1))
    cka = flat @ flat.T
    return rows + [{"op": "cka", "cka": cka.tolist(), "n": len(items),
                    "observation_ids": [i["id"] for i in items]}]


@torch.inference_mode()
def numerical(model, tokenizer, items, deadline):
    results = []
    for item in items:
        check_time(deadline)
        ids = torch.tensor([encode(tokenizer, item["prompt"])], device=device(model))
        reference = model(ids, last_token_only=True)[0, 0]
        _, cache = model(ids[:, :-1], use_cache=True, last_token_only=True)
        cached, _ = model(ids[:, -1:], kv_cache=cache, use_cache=True, last_token_only=True)
        def compare(name, output):
            evidence = agreement(reference.float(),output.float()) if (
                torch.isfinite(reference).all() and torch.isfinite(output).all()) else {"finite":False}
            results.append({"item_id":item["id"],"op":name,**evidence})

        for name, output in (("cached", cached[0, 0]), ("explicit_rope", model(ids, use_precomputed_rope=True, last_token_only=True)[0, 0])):
            compare(name,output)
        if device(model).type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                half = model(ids, last_token_only=True)[0, 0]
            compare("fp16_autocast",half.float())
    return results


@torch.inference_mode()
def weight_spectra(model, layers, rank, repeat, deadline):
    rows = []
    for index, (name, tensor) in enumerate(model.named_parameters()):
        layer = int(name.split(".")[1]) if name.startswith("blocks.") else None
        if tensor.ndim != 2 or (layer is not None and layer not in layers) or (layer is None and 0 not in layers):
            continue
        check_time(deadline)
        rows.append({"parameter": name, "layer": layer, "rank_requested": rank, "repeat": repeat,
                     **causal.spectrum(tensor.float(), rank=rank, seed=60210 + index + 10000 * repeat)})
    return rows


def benchmark(model, tokenizer, job, mode, deadline):
    from campaign.benchmarks import evaluate
    from campaign.scoring import choice
    name = job["benchmark"]
    rows = []
    if name == "gsm8k":
        out, _ = generated(model, tokenizer, job | {"model": "final"}, mode, deadline)
        return [{"item_id": r["item_id"], "correct": r.get("score", {}).get("objective_correct"),
                 "response_sha256": hashlib.sha256(r.get("text","").encode()).hexdigest(),
                 "generated_tokens": len(r.get("token_ids",[])),
                 "stop": r.get("stop"), "status": r.get("status", "scored")} for r in out]
    for item in job["items"]:
        check_time(deadline)
        try:
            if name == "mmlu" and item.get("letter_prompt"):
                results = choice(model, tokenizer, item["letter_prompt"], [" A", " B", " C", " D"], item["answer"])
            else:
                results = evaluate(model, tokenizer, item, name)
        except (ItemUnavailable, ValueError) as exc:
            rows.append({"item_id": item["id"], "status": "unscorable", "reason": str(exc)})
            continue
        if job.get("parity_ids") and item["id"] in job["parity_ids"] and "options" in results:
            prompt = item.get("letter_prompt", item["prompt"]) if name == "mmlu" else item["prompt"]
            choices = [" A", " B", " C", " D"] if name == "mmlu" else item["options"]
            check = []
            for answer in choices:
                prefix, labels = prefix_tokens(tokenizer,prompt,answer) if prompt.strip() else ([0],encode(tokenizer,answer))
                check.append(-sequence(model,prefix,labels)["nll"])
            original = [x["sum_logp"] for x in results["options"]]
            results["sequence_oracle_parity"] = {"max_abs_logp_error": max(abs(a-b) for a,b in zip(check,original)),
                                                   "raw_argmax_agrees": check.index(max(check)) == results["predictions"]["raw"]}
        if "options" in results:
            for option in results["options"]:
                option.pop("option", None)
                option.get("likelihood",{}).pop("ids",None)
        results.pop("ids",None)
        rows.append({"item_id": item["id"], "subject": item.get("subject"), "status": "scored", **results})
    return rows


def efficiency(model, tokenizer, items, deadline):
    rows = []
    for item in items:
        check_time(deadline)
        ids = encode(tokenizer, item["prompt"])
        for use_cache in (True, False):
            sync(device(model))
            t = time.monotonic()
            settings = BASELINE | {"max_new_tokens": 24, "kv_cache_enabled": use_cache}
            out, _ = generate_batch(model, tokenizer, [ids], settings, [102], deadline=deadline)
            sync(device(model))
            rows.append({"item_id": item["id"], "cached": use_cache, "seconds": time.monotonic() - t,
                         "generated_tokens": len(out[0].generated), "input_tokens": len(ids)})
    return rows
