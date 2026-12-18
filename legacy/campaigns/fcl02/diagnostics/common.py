"""Shared loading/generation helpers for FCL-02 diagnostics."""
import hashlib
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from lifelm_v02_week_3.transformer import LifeLMGPT
from lifelm_posttrain_v1.checkpoint import MODEL_CONFIG

ROOT = Path("independent-research/FCL-02-DIAGNOSTICS")
PANEL = Path("independent-research/FCL-02/FCL-02-RESULTS/panels/screening_panel_v1.jsonl")
TOKENIZER = ROOT / "tokenizer.json"

CHECKPOINTS = {
    "base": "independent-research/FCL-01/base.pt",
    "blend": "independent-research/FCL-01/blend_75_25.pt",
    "arm_a_fcl01": "independent-research/FCL-01/checkpoints/arm_a_final.pt",
    "sft64": "independent-research/FCL-02/checkpoints/sft64.pt",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_tokenizer():
    return Tokenizer.from_file(str(TOKENIZER))


def load_model(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    cfg = payload.get("model_config", MODEL_CONFIG)
    arch = {k: v for k, v in cfg.items() if k != "context_length"}
    expected = {k: v for k, v in MODEL_CONFIG.items() if k != "context_length"}
    if arch != expected:
        raise ValueError(f"unexpected architecture in {path}: {cfg}")
    model = LifeLMGPT(MODEL_CONFIG)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    return model


@torch.inference_mode()
def generate_cached(model, tokenizer, prompt, max_new=64, device="cpu"):
    ids = tokenizer.encode(prompt).ids
    input_ids = torch.tensor([ids], device=device)
    cache = None
    out, stopped = [], False
    t0 = time.time()
    for _ in range(max_new):
        if cache is None:
            logits, cache = model(input_ids, use_cache=True)
        else:
            logits, cache = model(torch.tensor([[next_id]], device=device),
                                  use_cache=True, kv_cache=cache)
        next_id = int(torch.argmax(logits[0, -1, :]).item())
        if next_id == 0:
            stopped = True
            break
        out.append(next_id)
    return {"ids": out, "text": tokenizer.decode(out), "n_generated": len(out),
            "stopped_on_eos": stopped, "seconds": round(time.time() - t0, 3)}


@torch.inference_mode()
def generate_uncached(model, tokenizer, prompt, max_new=32, device="cpu"):
    ids = tokenizer.encode(prompt).ids
    input_ids = torch.tensor([ids], device=device)
    out, stopped = [], False
    t0 = time.time()
    for _ in range(max_new):
        logits = model(input_ids)
        next_id = int(torch.argmax(logits[0, -1, :]).item())
        if next_id == 0:
            stopped = True
            break
        out.append(next_id)
        input_ids = torch.cat([input_ids, torch.tensor([[next_id]], device=device)], dim=1)
    return {"ids": out, "text": tokenizer.decode(out), "n_generated": len(out),
            "stopped_on_eos": stopped, "seconds": round(time.time() - t0, 3)}


@torch.inference_mode()
def token_ce(model, tokenizer, prompt, answer, device="cpu"):
    """Return per-position CE for answer tokens and EOS, plus ranks."""
    p = tokenizer.encode(prompt).ids
    a = tokenizer.encode(answer).ids
    ids = p + a + [0]
    p_len = len(p)
    if len(ids) > MODEL_CONFIG["context_length"]:
        raise ValueError("example exceeds context")
    t = torch.tensor([ids], device=device)
    logits = model(t)[0].float()
    logprobs = torch.log_softmax(logits, dim=-1)
    # index j predicts token j+1; answer tokens occupy ids[p_len .. p_len+len(a)-1]
    answer_ce, answer_logprob, ranks = [], [], []
    for k, tok in enumerate(a):
        j = p_len - 1 + k
        ce = float(-logprobs[j, tok])
        lp = float(logprobs[j, tok])
        rank = int((logits[j] > logits[j, tok]).sum().item()) + 1
        answer_ce.append(ce)
        answer_logprob.append(lp)
        ranks.append(rank)
    eos_j = len(ids) - 2
    eos_ce = float(-logprobs[eos_j, 0])
    eos_lp = float(logprobs[eos_j, 0])
    eos_rank = int((logits[eos_j] > logits[eos_j, 0]).sum().item()) + 1
    return {
        "prompt_tokens": len(p), "answer_tokens": len(a),
        "answer_ce_per_token": answer_ce, "answer_ce_sum": sum(answer_ce),
        "answer_logprob_sum": sum(answer_logprob),
        "answer_ce_mean": sum(answer_ce) / len(a) if a else None,
        "eos_ce": eos_ce, "eos_logprob": eos_lp, "eos_rank": eos_rank,
        "first_answer_rank": ranks[0] if ranks else None,
        "answer_token_ranks": ranks,
    }


def load_panel():
    return [json.loads(l) for l in open(PANEL)]
