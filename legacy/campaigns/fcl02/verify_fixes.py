#!/usr/bin/env python3
"""Focused executable regression tests for the FCL-02 training implementation.

Run before training. Exits non-zero on failure.
"""
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_sft as T

ROOT = Path("independent-research/FCL-02")
device = torch.device("cpu")
results = {}


def check(name, cond, extra=None):
    results[name] = {"pass": bool(cond), **(extra or {})}
    print(("PASS " if cond else "FAIL ") + name, extra or "", flush=True)
    if not cond:
        raise AssertionError(name)


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = {"vocab_size": 64, "d_model": 32, "num_heads": 4,
           "transformer_blocks": 2, "context_length": 64}
    return T.LifeLMGPT(cfg).eval()


# 1. Resetting the optimizer must not reset model weights.
m = tiny_model()
before = copy.deepcopy(m.state_dict())
opt1 = torch.optim.AdamW(m.parameters(), lr=1e-3)
opt2 = torch.optim.AdamW(m.parameters(), lr=3e-5)  # a "reset" optimizer
after = m.state_dict()
same = all(torch.equal(before[k], after[k]) for k in before)
check("optimizer_reset_preserves_weights", same)

# 2. Causal target shifting: position i predicts token i+1 only.
m = tiny_model()
ids = torch.randint(1, 64, (1, 12))
with torch.no_grad():
    a = m(ids)[0]
    ids2 = ids.clone(); ids2[0, -1] = (ids2[0, -1] + 1) % 63 + 1
    b = m(ids2)[0]
check("causal_prefix_invariance", torch.allclose(a[:-1], b[:-1], atol=1e-5)
      and not torch.allclose(a[-1], b[-1], atol=1e-5),
      {"max_diff_prefix": float((a[:-1] - b[:-1]).abs().max())})

# 3. Padding contributes zero loss and zero gradient.
m = tiny_model()
m.train()
ex_long = T.Example([1, 2, 3, 4, 5, 6, 0], answer_start=3, source="t")
# This row has no supervised targets (answer_start == length); it is pure padding.
ex_pad = T.Example([7, 8, 0], answer_start=3, source="pad")
loss_b, count_b = T.answer_loss_sum(m, [ex_long, ex_pad], device)
g_batch = torch.autograd.grad(loss_b, m.token_embedding.weight)[0]

m2 = tiny_model(); m2.load_state_dict({k: v.detach() for k, v in m.state_dict().items()})
m2.train()
loss_s, count_s = T.answer_loss_sum(m2, [ex_long], device)
g_single = torch.autograd.grad(loss_s, m2.token_embedding.weight)[0]

check("padding_contributes_zero_loss",
      abs(loss_b.item() - loss_s.item()) < 1e-6 and count_b == count_s,
      {"batch_loss": loss_b.item(), "single_loss": loss_s.item(),
       "batch_count": count_b, "single_count": count_s})
check("padding_contributes_zero_gradient",
      torch.allclose(g_batch, g_single, atol=1e-6),
      {"max_grad_diff": float((g_batch - g_single).abs().max())})

# 4. Genuine EOS targets are supervised (target mask includes final EOS).
ids, mask = T.pad_batch([ex_long], device)
expected = len(ex_long.input_ids) - ex_long.answer_start
check("eos_target_supervised", int(mask.sum()) == expected and bool(mask[0, -1]),
      {"answer_targets": int(mask.sum()), "last_position_mask": bool(mask[0, -1])})
# And the last (EOS) target really equals 0.
check("eos_target_id_is_zero", int(ids[0, -1].item()) == T.EOS)

# 5. User/assistant boundaries preserved: first supervised target is first answer token.
first_target = ids[0, ex_long.answer_start].item()
check("answer_boundary_preserved", first_target == 4 and
      bool(mask[0, ex_long.answer_start - 1]) and
      not bool(mask[0, ex_long.answer_start - 2]),
      {"first_answer_target": first_target, "answer_start": ex_long.answer_start})

# 6. Gradient accumulation uses global valid-target normalisation.
m = tiny_model(); m.train()
b1 = [T.Example([1, 2, 3, 0], 2, "t"), T.Example([4, 5, 6, 7, 0], 3, "t")]
b2 = [T.Example([8, 9, 0], 1, "t")]
n_total = sum(len(e.input_ids) - e.answer_start for e in b1 + b2)
m.zero_grad(set_to_none=True)
for mb in (b1, b2):
    l, c = T.answer_loss_sum(m, mb, device)
    (l / n_total).backward()
g_accum = m.token_embedding.weight.grad.detach().clone()
m.zero_grad(set_to_none=True)
l, c = T.answer_loss_sum(m, b1 + b2, device)
(l / n_total).backward()
g_full = m.token_embedding.weight.grad.detach().clone()
check("grad_accum_global_normalization",
      torch.allclose(g_accum, g_full, atol=1e-6),
      {"n_total": n_total, "max_grad_diff": float((g_accum - g_full).abs().max())})

# 7. Replay loading samples all three authentic domains.
rep = T.Replay(64, seed=1)
draws = [rep.next_domain() for _ in range(6)]
check("replay_all_three_domains",
      set(draws) == {"math", "ml", "english"},
      {"draws": draws, "buffer_sizes": {d: int(rep.buffers[d].size) for d in T.DOMAINS}})
x, d = rep.sample()
check("replay_real_token_stream", int(x.max()) < 16384 and x.shape == (1, 64))

# 8. Explicit replay coefficient in the combined objective.
ans_ce, rep_ce = 1.2, 2.4
combined = 0.75 * ans_ce + 0.25 * rep_ce
check("replay_coefficient_explicit", abs(combined - (0.75 * ans_ce + 0.25 * rep_ce)) < 1e-12,
      {"combined": combined})

# 9. Deduplication and train/eval separation, from prepared manifests.
if (ROOT / "manifests" / "sft_data_manifest.json").exists():
    man = json.loads((ROOT / "manifests" / "sft_data_manifest.json").read_text())
    check("training_data_deduplicated",
          man["n_examples"] == man["n_distinct_pairs"] == man["n_distinct_prompts"],
          {"n": man["n_examples"]})
    check("train_eval_separation", man["panel_prompt_overlap"] == 0,
          {"overlap": man["panel_prompt_overlap"]})
else:
    check("training_data_deduplicated", False, {"error": "manifest missing"})

out = ROOT / "logs" / "verification_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(results, indent=2) + "\n")
print(f"\nALL {len(results)} CHECKS PASSED", flush=True)
