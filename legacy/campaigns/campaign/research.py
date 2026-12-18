"""Bounded, reversible interventions over the existing Transformer modules."""
from contextlib import ExitStack
import math

import torch

from .generation import agreement


@torch.inference_mode()
def investigate(model, tokenizer, case):
    device = model.token_embedding.weight.device
    text = case.get("text", "The tag for the red folder is seven. The tag for the red folder is")
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    target_tokens = tokenizer.encode(case.get("target", " seven"), add_special_tokens=False).ids
    target = target_tokens[0]
    x = torch.tensor([ids], device=device)
    kind = case["intervention"]
    layer = case.get("layer", 0)
    head = case.get("head", 0)
    block = model.blocks[layer]
    with ExitStack() as cleanup:
        baseline = model(x, use_precomputed_rope=True)[0, -1].float()
        if kind in {"baseline", "block", "attention", "mlp", "head", "head_mean", "multiblock", "early_exit", "patch", "patch_control"}:
            if kind in {"block", "multiblock", "early_exit"}:
                layers = case.get("layers", [layer])
                for index in layers:
                    hook = model.blocks[index].register_forward_hook(lambda module, args, result: args[0])
                    cleanup.callback(hook.remove)
            if kind in {"attention", "mlp"}:
                module = block.attention if kind == "attention" else block.ffn
                hook = module.register_forward_hook(lambda mod, args, result: torch.zeros_like(result))
                cleanup.callback(hook.remove)
            if kind in {"head", "head_mean"}:
                def ablate(mod, args):
                    value = args[0].clone().reshape(1, len(ids), model.config["num_heads"], -1)
                    values = value[:, :, head, :]
                    value[:, :, head, :] = 0 if kind == "head" else values.mean(1, keepdim=True)
                    return (value.reshape_as(args[0]),)
                cleanup.callback(block.attention.out_proj.register_forward_pre_hook(ablate).remove)
            if kind in {"patch", "patch_control"}:
                corrupted = tokenizer.encode(text.replace("red folder is seven", "red folder is eight")).ids
                if len(corrupted) != len(ids):
                    return {"status": "unavailable", "reason": "Unequal tokenized counterfactual lengths"}
                replacement = []
                hook = block.register_forward_hook(lambda mod, args, y: replacement.append(y.clone()))
                with hook:
                    model(x, use_precomputed_rope=True)
                x = torch.tensor([corrupted], device=device)
                baseline = model(x, use_precomputed_rope=True)[0, -1].float()
                position = -1 if kind == "patch" else 0
                def patch(mod, args, y):
                    value = y.clone()
                    value[:, position] = replacement[0][:, position]
                    return value
                cleanup.callback(block.register_forward_hook(patch).remove)
            changed = model(x, use_precomputed_rope=True)[0, -1].float()
            rate = float(changed.log_softmax(-1)[target] - baseline.log_softmax(-1)[target])
            evidence = {"delta_nll": -rate, "baseline_target_nll": -float(baseline.log_softmax(-1)[target]),
                        "intervention_target_nll": -float(changed.log_softmax(-1)[target]),
                        "distribution": agreement(baseline, changed), "top_id": int(changed.argmax()),
                        "baseline_top_id": int(baseline.argmax()), "target_id": target,
                        "target_top1": bool(changed.argmax() == target)}
        elif kind in {"attention_rows", "lens"}:
            positions = (min(1, len(ids)-1), len(ids)-1)
            head_ids = tuple(range(min(4, model.config["num_heads"])))
            rows = {}
            x_hidden = model.token_embedding(x)
            rope = model.rope_cos, model.rope_sin
            lens = []
            for i, module in enumerate(model.blocks):
                query = (head_ids, tuple(dict.fromkeys(positions)), rows) if kind == "attention_rows" and i == layer else None
                x_hidden = module(x_hidden, rope_tables=rope, attention_rows=query)
                if kind == "lens":
                    logits = model.lm_head(model.final_norm(x_hidden[:, -1]))[0].float()
                    p = logits.softmax(-1)
                    lens.append({"layer": i, "target_rank": int((logits > logits[target]).sum()) + 1,
                                 "target_probability": float(p[target]), "top_ids": logits.topk(5).indices.tolist(),
                                 "entropy": float(-torch.special.xlogy(p, p).sum())})
            final = model.lm_head(model.final_norm(x_hidden[:, -1]))[0].float()
            evidence = {"layers": lens, "lens_final_agreement": agreement(baseline, final),
                        "attention": [{"head": h, "position": p, "weights": weights[0].tolist(),
                                       "mass": float(weights.sum()), "future_mass": float(weights[0, p+1:].sum()),
                                       "entropy": float(-torch.special.xlogy(weights, weights).sum()),
                                       "mean_distance": sum((p-j)*w for j, w in enumerate(weights[0, :p+1].tolist()))}
                                      for (h, p), weights in rows.items()]}
        elif kind == "embedding":
            weights = model.token_embedding.weight.float()
            norms = weights.norm(dim=1)
            selected = sorted(set(ids) | {0, target})
            unit = torch.nn.functional.normalize(weights, dim=1)
            sim = unit[selected] @ unit.T
            index = torch.arange(len(selected), device=device)
            sim[index, selected] = -1
            scores, neighbors = sim.topk(8)
            centered = weights[selected] - weights[selected].mean(0)
            u, s, _ = torch.linalg.svd(centered, full_matrices=False)
            evidence = {"norms": {"mean": float(norms.mean()), "std": float(norms.std()),
                                  "min": float(norms.min()), "max": float(norms.max())},
                        "selected": selected, "neighbors": neighbors.tolist(), "cosines": scores.tolist(),
                        "pca": (u[:, :2] * s[:2]).tolist()}
        else:
            raise ValueError(f"Unknown intervention {kind}")
    restored = model(x, use_precomputed_rope=True)[0, -1].float()
    if not torch.equal(restored, baseline):
        raise ValueError("Baseline logits were not restored after intervention")
    return evidence | {"baseline_restored": True, "input_ids": ids}


@torch.inference_mode()
def representation(model, reference, tokenizer, texts):
    def capture(instance):
        out = [[] for _ in instance.blocks]
        with ExitStack() as cleanup:
            for index, block in enumerate(instance.blocks):
                def save(module, args, result, i=index):
                    out[i].append(result[0].float().cpu())
                cleanup.callback(block.register_forward_hook(save).remove)
            for text in texts:
                ids = tokenizer.encode(text).ids
                instance(torch.tensor([ids], device=instance.token_embedding.weight.device), last_token_only=True)
        return [torch.cat(rows) for rows in out]

    left, right = capture(model), capture(reference)
    rows = []
    for index, (a, b) in enumerate(zip(left, right)):
        cosine = torch.nn.functional.cosine_similarity(a, b).mean()
        ac, bc = a - a.mean(0), b - b.mean(0)
        x, y = ac @ ac.T, bc @ bc.T
        cka = (x * y).sum() / (x.norm() * y.norm()).clamp_min(1e-12)
        rows.append({"layer": index, "cosine": float(cosine), "centered_linear_cka": float(cka),
                     "left_activation_norm": float(a.norm(dim=-1).mean()),
                     "right_activation_norm": float(b.norm(dim=-1).mean()), "tokens": len(a)})
    other = dict(reference.named_parameters())
    deltas = [{"name": name, "norm": float((p.float() - other[name].float()).norm()), "reference_norm": float(other[name].float().norm())}
              for name, p in model.named_parameters()]
    return {"representation": rows, "weight_delta": deltas}
