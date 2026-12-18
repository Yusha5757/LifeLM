"""Controlled attention interventions. Descriptive rankings and causal effects use separate probes."""
from collections import defaultdict
from contextlib import ExitStack
import math
import random

import torch


def head_values(model, inputs, heads=(), *, mode="zero", donor=None):
    groups = defaultdict(list)
    for layer, head in heads:
        groups[layer].append(head)
    device = model.token_embedding.weight.device
    x = torch.tensor([inputs], device=device)
    with ExitStack() as handles:
        for layer, indices in groups.items():
            attn = model.blocks[layer].attention
            def intervene(module, args, indices=indices, attn=attn, layer=layer):
                shape = args[0].shape
                values = args[0].reshape(*shape[:2], attn.num_heads, attn.head_dim).clone()
                view = values[:, :, indices, :]
                if mode == "zero":
                    values[:, :, indices, :] = 0
                elif mode == "mean":
                    values[:, :, indices, :] = view.mean(1, keepdim=True)
                else:
                    values[:, -1:, indices, :] = donor[layer][:, -1:, indices, :]
                return (values.reshape(shape),)
            handles.callback(attn.out_proj.register_forward_pre_hook(intervene).remove)
        return model(x, use_precomputed_rope=True, last_token_only=True)[0, -1].float()


def donors(model, inputs, heads):
    states = {}
    device = model.token_embedding.weight.device
    with ExitStack() as handles:
        for layer in sorted({layer for layer, _ in heads}):
            attention = model.blocks[layer].attention
            def capture(module, args, layer=layer, a=attention):
                x = args[0]
                states[layer] = x.reshape(*x.shape[:2], a.num_heads, a.head_dim).clone()
            handles.callback(attention.out_proj.register_forward_pre_hook(capture).remove)
        model(torch.tensor([inputs], device=device), use_precomputed_rope=True, last_token_only=True)
    return states


def measure(logits, target):
    value = logits.log_softmax(-1)[target]
    return {"nll": -float(value), "target_probability": float(value.exp()),
            "target_top1": int(logits.argmax()) == target, "top_id": int(logits.argmax())}


def assert_restored(model, inputs, expected):
    torch.testing.assert_close(head_values(model, inputs), expected, rtol=0, atol=0)


@torch.inference_mode()
def pairs(model, tokenizer, specs):
    """Super/sub-additivity of target-loss changes under selected joint interventions."""
    text = "The tag for the red folder is seven. The tag for the red folder is"
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    target = tokenizer.encode(" seven", add_special_tokens=False).ids[0]
    raw = head_values(model, ids)
    baseline = measure(raw, target)
    results = []
    for spec in specs:
        selected = [tuple(head) for head in spec["heads"]]
        parts = [measure(head_values(model, ids, [head]), target) for head in selected]
        joint = measure(head_values(model, ids, selected), target)
        delta = joint["nll"] - baseline["nll"]
        singular = [item["nll"] - baseline["nll"] for item in parts]
        assert_restored(model, ids, raw)
        results.append(spec | {"baseline": baseline, "individual": parts, "combined": joint,
                               "individual_delta": singular, "joint_delta": delta,
                               "interaction_nll": delta - sum(singular), "baseline_restored": True})
    return results


def sequences(tokenizer, seed, tokenizer_vocab):
    # Use exact model token IDs from familiar single tokens. Symbols are sampled
    # without replacement, so the target and query do not appear accidentally.
    words = " red blue green gray black white north south east west apple orange river ocean stone wood cat dog sun moon hill road door room table box train boat snow rain sand tree grass metal glass water wind".split()
    pool = sorted({encoded[0] for word in words
                   if len(encoded := tokenizer.encode(" "+word, add_special_tokens=False).ids) == 1
                   and 0 < encoded[0] < tokenizer_vocab})
    if len(pool) < 8:
        pool = list(range(1, min(32, tokenizer_vocab)))
    rng = random.Random(seed)
    a, b, c, d, e, f, g, h = rng.sample(pool, 8)
    # First query token appears immediately before the target. Corruption
    # preserves the prefix and target occurrence while replacing that query.
    return [
        {"task": "repeated_pattern", "clean": [d,e,a,b,c,f,d,e,a], "corrupt": [d,e,g,b,c,f,d,e,a],
         "control": [d,e,a,h,c,f,d,e,a], "target":b, "source_position":3},
        {"task": "copy", "clean": [a,b,c,d,e,f,a], "corrupt": [g,b,c,d,e,f,a],
         "control": [a,h,c,d,e,f,a], "target":b, "source_position":1},
    ]


@torch.inference_mode()
def describe_attention(model, ids, source_position):
    x = torch.tensor([ids], device=model.token_embedding.weight.device)
    hidden = model.token_embedding(x)
    heads = tuple(range(model.config["num_heads"]))
    rows = []
    for i, block in enumerate(model.blocks):
        out = {}
        hidden = block(hidden, rope_tables=(model.rope_cos, model.rope_sin),
                       attention_rows=(heads, (len(ids)-1,), out))
        for head in heads:
            weights = out[(head,len(ids)-1)][0]
            rows.append({"layer":i, "head":head, "source_mass":float(weights[source_position]),
                         "chance_uniform":1/len(ids), "source_rank":int((weights > weights[source_position]).sum())+1})
    return rows


@torch.inference_mode()
def induction(model, tokenizer, seeds, *, target_heads=2, discovery=3):
    observations = []
    movement = defaultdict(list)
    for seed in seeds[:discovery]:
        for item in sequences(tokenizer, seed, model.config["vocab_size"]):
            clean = describe_attention(model, item["clean"], item["source_position"])
            corrupt = describe_attention(model, item["corrupt"], item["source_position"])
            for a, b in zip(clean, corrupt):
                movement[(a["layer"], a["head"])].append(a["source_mass"]-b["source_mass"])
            observations.append({"kind":"descriptive", "seed":seed, "task":item["task"],
                                 "source_position":item["source_position"], "clean":clean, "corrupt":corrupt})
    selected = sorted(movement, key=lambda h: (-sum(movement[h])/len(movement[h]), h))[:target_heads]
    random_head = random.Random(13027).sample([h for h in sorted(movement) if h not in selected], len(selected))
    for seed in seeds[discovery:]:
        for item in sequences(tokenizer, seed, model.config["vocab_size"]):
            target = item["target"]
            clean = head_values(model,item["clean"])
            corrupt = head_values(model,item["corrupt"])
            baselines = {"clean":measure(clean,target),"corrupt":measure(corrupt,target),
                         "value_control":measure(head_values(model,item["control"]),target)}
            for control, heads in [("selected",selected),("random",random_head)]:
                for head in heads:
                    zero = measure(head_values(model,item["clean"],[head]),target)
                    values = donors(model,item["clean"],[head])
                    patch = measure(head_values(model,item["corrupt"],[head],mode="patch",donor=values),target)
                    assert_restored(model,item["clean"],clean)
                    assert_restored(model,item["corrupt"],corrupt)
                    observations.append({"kind":"intervention", "seed":seed, "control":control, "head":head,
                                         "task":item["task"],"inputs":item,"baselines":baselines,
                                         "zero":zero,"patch":patch,
                                         "ablation_nll_change":zero["nll"]-baselines["clean"]["nll"],
                                         "patch_nll_restored":baselines["corrupt"]["nll"]-patch["nll"],
                                         "baseline_restored":True})
    return observations


def spectrum(matrix, rank=16, seed=42):
    """Random range projection with one power iteration; exact total Frobenius energy."""
    energy = float(matrix.square().sum())
    if energy == 0:
        return {"leading_singular_values": [], "captured_energy": 0., "stable_rank_estimate":0.,
                "projected_entropy_rank":0., "method":"zero matrix"}
    width = min(rank + 8, *matrix.shape)
    rng = torch.Generator(device=matrix.device).manual_seed(seed)
    omega = torch.randn((matrix.shape[1], width), generator=rng, device=matrix.device)
    q = torch.linalg.qr(matrix @ omega, mode="reduced").Q
    other = torch.linalg.qr(matrix.T @ q, mode="reduced").Q
    q = torch.linalg.qr(matrix @ other, mode="reduced").Q
    sv = torch.linalg.svdvals(q.T @ matrix)[:rank]
    energy_p = sv.square()
    p = energy_p / energy_p.sum()
    return {"leading_singular_values":sv.tolist(), "captured_energy":min(1.,float(energy_p.sum())/energy),
            "stable_rank_estimate":energy/float(energy_p[0]), "projected_entropy_rank":float((-torch.special.xlogy(p,p).sum()).exp()),
            "method":"oversampled randomized range, one power iteration; entropy rank within retained spectrum"}


@torch.inference_mode()
def drift(model, other, *, rank=16, short=False):
    left, right = dict(model.named_parameters()), dict(other.named_parameters())
    if left.keys() != right.keys():
        raise ValueError("Checkpoint parameter names differ")
    last = len(model.blocks)-1
    layers = {0} if short else {0,last//3,2*last//3,last}
    rows = []
    for i, (name, before) in enumerate(left.items()):
        after = right[name]
        if before.shape != after.shape:
            raise ValueError(f"Shape differs at {name}")
        layer = int(name.split(".")[1]) if name.startswith("blocks.") else None
        component = ("attention" if ".attention." in name else "mlp" if ".ffn." in name else
                     "embedding" if "embedding" in name else "output" if "lm_head" in name else "normalization")
        delta = after.float() - before.float()
        norm, base = float(delta.norm()), float(before.float().norm())
        row = {"parameter":name,"layer":layer,"component":component,"delta_norm":norm,"reference_norm":base,
               "relative_norm":norm/base if base else None,"delta_energy":norm**2}
        if delta.ndim == 2 and (layer in layers or component in {"embedding","output"}):
            row["spectrum"] = spectrum(delta,rank=rank,seed=4629+i)
        rows.append(row)
    return rows
