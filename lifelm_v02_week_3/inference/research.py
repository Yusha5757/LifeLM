"""Bounded local research operations over authenticated LifeLM assets."""

from dataclasses import dataclass
import json
import math

import torch

from lifelm_v02_week_3.inference.candidates import score_token_ids
from lifelm_v02_week_3.inference.load_model import resolve_tokenizer_path
from lifelm_v02_week_3.inference.sampling import sample_next



def bounded_ids(ids, vocabulary, maximum=256):
    if (not isinstance(ids, (list, tuple)) or not 1 <= len(ids) <= maximum
        or any(type(i) is not int or not 0 <= i < vocabulary for i in ids)):
        raise ValueError("Expected a nonempty bounded list of valid token IDs")
    return list(ids)


class TokenizerLab:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def encode(self, text: str) -> dict:
        if not isinstance(text, str) or len(text) > 8192:
            raise ValueError("Tokenizer input exceeds limit")
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        return {"ids": encoded.ids, "tokens": encoded.tokens, "count": len(encoded.ids),
                "offsets": encoded.offsets, "provenance": "tokenizer"}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> dict:
        ids = bounded_ids(ids, self.tokenizer.get_vocab_size(), 2048)
        return {"text": self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens),
                "tokens": [self.tokenizer.id_to_token(i) for i in ids], "provenance": "tokenizer"}

    def vocabulary(self, offset: int = 0, limit: int = 32, search: str = "") -> dict:
        self._page(offset, limit)
        if not isinstance(search, str) or len(search) > 64:
            raise ValueError("Invalid vocabulary search")
        tokens = sorted(self.tokenizer.get_vocab().items(), key=lambda item: item[1])
        filtered = [(token, index) for token, index in tokens if search.casefold() in token.casefold()]
        return {"total": len(filtered), "offset": offset,
                "tokens": [{"id": i, "token": token} for token, i in filtered[offset:offset + limit]]}

    def special_tokens(self) -> list[dict]:
        return [item for item in json.loads(self.tokenizer.to_str()).get("added_tokens", []) if item["special"]]

    def merges(self, offset: int = 0, limit: int = 32) -> dict:
        self._page(offset, limit)
        model = json.loads(self.tokenizer.to_str())["model"]
        merges = model.get("merges")
        return {"available": merges is not None, "model_type": model["type"],
                "total": len(merges) if merges is not None else 0,
                "merges": merges[offset:offset + limit] if merges is not None else []}

    def compare(self, texts: list[str]) -> list[dict]:
        if not isinstance(texts, list) or not 1 <= len(texts) <= 8 or any(
            not isinstance(text, str) or len(text) > 1024 for text in texts
        ):
            raise ValueError("Provide up to eight bounded comparison texts")
        return [self.encode(text) for text in texts]

    @staticmethod
    def _page(offset, limit):
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 64:
            raise ValueError("Invalid page")


def open_tokenizer_lab() -> TokenizerLab:
    from tokenizers import Tokenizer
    return TokenizerLab(Tokenizer.from_file(str(resolve_tokenizer_path())))


def _indices(values, ceiling, maximum, *, allow_empty=True):
    if (not isinstance(values, (tuple, list)) or len(values) > maximum or not allow_empty and not values
        or any(type(i) is not int or not 0 <= i < ceiling for i in values) or len(set(values)) != len(values)):
        raise ValueError("Invalid research indices")
    return tuple(values)


def _interrupted(cancellation):
    if cancellation is not None and cancellation.is_set():
        raise InterruptedError("Research request cancelled")


def _top(logits, count):
    scores, ids = logits.float().topk(count)
    return [{"id": int(idx), "logit": float(score)} for idx, score in zip(ids, scores)]


@torch.inference_mode()
def inspect_transformer(model, ids, *, layers=(), heads=(), positions=(), masked_heads=(),
                        skip_blocks=(), lens_layers=(), top_k=5, cancellation=None):
    """Run request-local inspection with no KV cache. Layer IDs are zero-based."""
    ids = bounded_ids(ids, model.config["vocab_size"], min(256, model.config["context_length"]))
    layer_count = len(model.blocks)
    head_count = model.config["num_heads"]
    layers = _indices(layers, layer_count, 4)
    heads = _indices(heads, head_count, 4, allow_empty=not layers)
    positions = _indices(positions, len(ids), 8, allow_empty=not layers)
    skip_blocks = _indices(skip_blocks, layer_count, 4)
    lens_layers = _indices(lens_layers, layer_count, 8)
    if set(layers) & set(skip_blocks):
        raise ValueError("A skipped block has no attention probabilities")
    if not isinstance(masked_heads, (tuple, list)) or len(masked_heads) > 8:
        raise ValueError("Invalid head mask list")
    masks = {}
    for pair in masked_heads:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Head masks are layer/head pairs")
        layer, head = pair
        _indices([layer], layer_count, 1)
        _indices([head], head_count, 1)
        if layer in skip_blocks:
            raise ValueError("A skipped block cannot receive a head mask")
        if layer not in masks:
            masks[layer] = torch.ones(head_count)
        masks[layer][head] = 0
    if type(top_k) is not int or not 1 <= top_k <= min(16, model.config["vocab_size"]):
        raise ValueError("Invalid research top-k")
    _interrupted(cancellation)
    x = model.token_embedding(torch.tensor([ids], dtype=torch.long))
    rope = model.rope_cos, model.rope_sin
    attention = []
    lens = []
    for index, block in enumerate(model.blocks):
        _interrupted(cancellation)
        if index in skip_blocks:
            continue
        rows = {}
        query = (heads, positions, rows) if index in layers else None
        x = block(x, rope_tables=rope, head_mask=masks.get(index), attention_rows=query)
        for (head, pos), weights in rows.items():
            attention.append({"layer": index, "head": head, "position": pos, "probabilities": weights[0].tolist()})
        if index in lens_layers:
            projected = model.lm_head(model.final_norm(x[:, -1:]))[0, 0]
            lens.append({"layer": index, "position": len(ids) - 1, "top": _top(projected, top_k)})
    _interrupted(cancellation)
    final = model.lm_head(model.final_norm(x[:, -1:]))[0, 0]
    return {"provenance": "native_research", "token_ids": ids, "attention": attention, "logit_lens": lens,
            "top": _top(final, top_k), "masked_heads": [list(pair) for pair in masked_heads],
            "skipped_blocks": list(skip_blocks), "cache_mode": "disabled"}


@torch.inference_mode()
def next_token(model, ids, *, top_k=5, temperature=0.0, seed=42):
    ids = bounded_ids(ids, model.config["vocab_size"], min(256, model.config["context_length"]))
    logits = model(torch.tensor([ids]), last_token_only=True, use_precomputed_rope=True)[0, -1]
    record = {}
    sample_next(logits, torch.Generator().manual_seed(seed), temperature=temperature, top_p=1.0,
                diagnostics=record, diagnostic_top_k=top_k)
    return {"provenance": "native_research", "token_ids": ids, "distribution": record}


@dataclass(frozen=True)
class ManualTokens:
    """Immutable prompt plus externally selected token IDs, with bounded branches."""
    prompt_ids: tuple[int, ...]
    selected_ids: tuple[int, ...] = ()

    def append(self, token_id: int, vocabulary_size: int, context_limit: int = 256):
        if type(context_limit) is not int or not 1 <= context_limit <= 256 or len(self.selected_ids) >= 32:
            raise ValueError("Manual branch limit exceeded")
        ids = (*self.prompt_ids, *self.selected_ids, token_id)
        bounded_ids(ids, vocabulary_size, context_limit)
        return ManualTokens(self.prompt_ids, self.selected_ids + (token_id,))

    def reset(self):
        return ManualTokens(self.prompt_ids)

    def inspect(self, model, *, top_k=5, temperature=0.0, seed=42):
        if len(self.selected_ids) > 32:
            raise ValueError("Manual branch exceeds limit")
        return next_token(model, self.prompt_ids + self.selected_ids, top_k=top_k, temperature=temperature,
                          seed=seed) | {"externally_selected": list(self.selected_ids)}


@torch.inference_mode()
def embedding_similarity(model, tokenizer, token_id: int, compare_id=None, *, neighbors=8, include_special=False):
    weights = model.token_embedding.weight.detach().float()
    ids = bounded_ids([token_id] if compare_id is None else [token_id, compare_id], len(weights), 2)
    if type(neighbors) is not int or not 0 <= neighbors <= 32 or type(include_special) is not bool:
        raise ValueError("Invalid neighbor options")
    special = {item["id"] for item in TokenizerLab(tokenizer).special_tokens()}
    norm = weights.norm(dim=-1)
    target = weights[token_id]
    scores = (weights @ target) / (norm * norm[token_id]).clamp_min(torch.finfo(torch.float32).tiny)
    valid = (norm > 0) & (norm[token_id] > 0)
    result = {"provenance": "learned_embeddings", "id": token_id, "token": tokenizer.id_to_token(token_id),
              "special": token_id in special, "dims": target.numel(), "norm": float(norm[token_id]),
              "neighbors": [], "embedding": target.tolist()}
    if len(ids) > 1:
        result.update(compare_id=compare_id, compare_norm=float(norm[compare_id]),
                      cosine=float(scores[compare_id]) if valid[compare_id] else None)
    valid[token_id] = False
    if not include_special:
        valid[list(special)] = False
    ordered = scores.masked_fill(~valid, -torch.inf).argsort(descending=True, stable=True)[:neighbors]
    result["neighbors"] = [{"id": int(i), "token": tokenizer.id_to_token(int(i)), "cosine": float(scores[i])}
                           for i in ordered if valid[i]]
    return result


@torch.inference_mode()
def parameter_statistics(model, names=(), bins=8):
    if (not isinstance(names, (tuple, list)) or len(names) > 8
        or any(not isinstance(name, str) or len(name) > 100 for name in names)
        or type(bins) is not int or not 2 <= bins <= 32):
        raise ValueError("Invalid parameter statistics request")
    tensors = dict(model.named_parameters())
    if set(names) - tensors.keys():
        raise ValueError("Unknown parameter name")
    entries = [{"name": name, "shape": list(tensor.shape), "count": tensor.numel(), "dtype": str(tensor.dtype)}
               for name, tensor in tensors.items()]
    table = {entry["name"]: entry for entry in entries}
    for name in names:
        tensor = tensors[name].detach().float()
        lo, hi = float(tensor.min()), float(tensor.max())
        table[name].update(mean=float(tensor.mean()), std=float(tensor.std(unbiased=False)), minimum=lo,
                           maximum=hi, norm=float(tensor.norm()),
                           histogram=torch.histc(tensor, bins=bins, min=lo, max=hi).int().tolist())
    return {"provenance": "model_parameters", "parameter_count": sum(item["count"] for item in entries),
            "tensors": entries}


def per_token_loss(model, ids):
    ids = bounded_ids(ids, model.config["vocab_size"], min(257, model.config["context_length"]))
    result = score_token_ids(model, ids[:1], ids[1:])
    mean = -result["mean_log_probability"]
    return {"provenance": "native_teacher_forced", "token_ids": ids, "target_ids": ids[1:],
            "target_positions": result["target_positions"], "nll": [-prob for prob in result["per_token_log_probabilities"]],
            "mean_cross_entropy": mean, "perplexity": math.exp(mean) if mean < 709 else None}
