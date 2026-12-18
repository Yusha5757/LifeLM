"""Read-only teacher forcing and benchmark scoring on verified token boundaries."""
import math

import torch

from .metrics import bpb, prefix_tokens


class ItemUnavailable(ValueError):
    pass


@torch.inference_mode()
def likelihood(model, prefix, target, *, chunk=256):
    if not prefix or not target:
        raise ItemUnavailable("A nonempty conditioning prefix and target are required")
    device = model.token_embedding.weight.device
    capacity = model.config["context_length"]
    tokens = list(prefix) + list(target)
    cursor = len(prefix)
    result = {key: [] for key in ("positions", "ids", "nll", "confidence", "top1", "top5", "entropy", "brier")}
    physical = 0
    forwards = 0
    flops = 0
    d, layers, vocab = model.config["d_model"], len(model.blocks), model.config["vocab_size"]
    matrix = sum(p.numel() for name, p in model.named_parameters()
                 if p.ndim == 2 and ".weight" in name and name not in {"token_embedding.weight", "lm_head.weight"})
    while cursor < len(tokens):
        block = min(chunk, capacity - 1, len(tokens) - cursor)
        end = cursor + block
        start = max(0, end - 1 - capacity)
        inputs = torch.tensor([tokens[start:end - 1]], device=device)
        labels = torch.tensor(tokens[cursor:end], device=device)
        logits = model(inputs, use_precomputed_rope=True)[0, cursor - start - 1:].float()
        if not torch.isfinite(logits).all():
            raise ItemUnavailable("Nonfinite likelihood logits")
        logp = logits.log_softmax(-1)
        probs = logp.exp()
        hit = probs.gather(1, labels[:, None])[:, 0]
        top = probs.topk(min(5, probs.shape[-1]), dim=-1)
        result["positions"].extend(range(cursor, end))
        result["ids"].extend(labels.tolist())
        result["nll"].extend((-logp.gather(1, labels[:, None])[:, 0]).tolist())
        result["confidence"].extend(top.values[:, 0].tolist())
        result["top1"].extend((top.indices[:, 0] == labels).tolist())
        result["top5"].extend((top.indices == labels[:, None]).any(1).tolist())
        result["entropy"].extend((-probs * logp).sum(-1).tolist())
        result["brier"].extend((probs.square().sum(-1) - 2 * hit + 1).tolist())
        width = inputs.numel()
        physical += width
        flops += 2 * matrix * width + 2 * layers * d * width * (width + 1) + 2 * vocab * d * width
        forwards += 1
        cursor = end
    return result | {"sum_logp": -sum(result["nll"]), "teacher_forced_tokens": len(target),
                     "physical_tokens": physical, "forward_batches": forwards, "analytic_forward_flops": flops}


def choice(model, tokenizer, prompt, options, answer, *, ranking="raw"):
    if len(options) < 2 or not 0 <= answer < len(options):
        raise ItemUnavailable("Invalid benchmark options")
    results = []
    for option in options:
        prefix, target = prefix_tokens(tokenizer, prompt, option) if prompt.strip() else ([0], tokenizer.encode(option).ids)
        scores = likelihood(model, prefix, target)
        results.append({"option": option, "conditioning_tokens": len(prefix), "target_tokens": len(target),
                        "sum_logp": scores["sum_logp"], "char_normalized": scores["sum_logp"] / max(1, len(option.lstrip())),
                        "token_normalized": scores["sum_logp"] / len(target), "likelihood": scores})
    columns = {"raw": "sum_logp", "characters": "char_normalized", "tokens": "token_normalized"}
    predictions = {name: max(range(len(results)), key=lambda i: results[i][key]) for name, key in columns.items()}
    values = torch.tensor([r[columns[ranking]] for r in results], dtype=torch.float64).softmax(0)
    decision = predictions[ranking]
    entropy = float(-(values * values.clamp_min(1e-300).log()).sum())
    return {"options": results, "answer_index": answer, "predictions": predictions,
            "predicted_index": decision, "correct": decision == answer, "option_probabilities": values.tolist(),
            "confidence": float(values[decision]), "entropy": entropy,
            "confidence_margin": float(values.topk(2).values.diff().abs().item()),
            "brier": float(values.square().sum() - 2 * values[answer] + 1),
            "ranking": ranking, "teacher_forced_tokens": sum(r["target_tokens"] for r in results),
            "analytic_forward_flops": sum(r["likelihood"]["analytic_forward_flops"] for r in results),
            "physical_tokens": sum(r["likelihood"]["physical_tokens"] for r in results),
            "forward_batches": sum(r["likelihood"]["forward_batches"] for r in results)}


def text_score(model, tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    exact = decoded == text
    r = likelihood(model, [0], ids)
    nll = -r["sum_logp"]
    return r | {"tokenizer_roundtrip": exact, "raw_bytes": len(text.encode()), "raw_characters": len(text),
                "bpb": bpb(nll, len(text.encode())) if exact else None,
                "bits_per_character": bpb(nll, len(text)) if exact else None,
                "ppl": math.exp(nll / len(ids)) if nll / len(ids) < 709 else None,
                "boundary": "independent document with EOS-as-BOS"}
