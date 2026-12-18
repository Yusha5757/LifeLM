#!/usr/bin/env python3
"""Executable numerical test for the global answer-CE logging fix."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_sft_logging_fixed as T

ROOT = Path("independent-research/FCL-02-DIAGNOSTICS")
device = torch.device("cpu")
results = {}


def check(name, cond, extra):
    results[name] = {"pass": bool(cond), **extra}
    print(("PASS " if cond else "FAIL ") + name, extra, flush=True)
    if not cond:
        raise AssertionError(name)


torch.manual_seed(7)
cfg = {"vocab_size": 64, "d_model": 32, "num_heads": 4,
       "transformer_blocks": 2, "context_length": 64}
model = T.LifeLMGPT(cfg).eval()
model.train()

# Unequal microbatches: valid target counts 2, 2, 5 (len - answer_start).
examples = [
    T.Example([1, 2, 3, 0], answer_start=2, source="a"),           # 2 targets
    T.Example([4, 5, 6, 7, 0], answer_start=3, source="b"),        # 2 targets
    T.Example([8, 9, 10, 11, 12, 0], answer_start=1, source="c"),  # 5 targets
]
micro_sizes = [1, 2]
micro_stats = []
for i in range(0, len(examples), 1):  # unequal: 1 then 2 examples
    micro = examples[i:i + 1] if i == 0 else examples[1:]
    if i > 0:
        break
    loss_sum, count = T.answer_loss_sum(model, micro, device)
    micro_stats.append((loss_sum.item(), count))
micro = examples[1:]
loss_sum, count = T.answer_loss_sum(model, micro, device)
micro_stats.append((loss_sum.item(), count))

total_count = sum(c for _, c in micro_stats)
corrected = sum(s for s, _ in micro_stats) / total_count
old_mean_of_means = sum(s / c for s, c in micro_stats) / len(micro_stats)
direct_sum, direct_count = T.answer_loss_sum(model, examples, device)
direct = direct_sum.item() / direct_count

check("unequal_microbatch_global_mean_matches_full_batch",
      abs(corrected - direct) < 1e-6,
      {"corrected": corrected, "direct": direct, "counts": [c for _, c in micro_stats]})
check("old_mean_of_means_is_wrong_on_unequal_microbatches",
      abs(old_mean_of_means - direct) > 1e-3,
      {"old_mean_of_means": old_mean_of_means, "error": old_mean_of_means - direct})

# Update-level synthetic check: unequal valid-target counts across updates.
raw = [(4.0, 2), (8.0, 10)]
global_mean = sum(s for s, _ in raw) / sum(c for _, c in raw)
artifact_mean = sum(s / c for s, c in raw) / len(raw)
check("unequal_update_global_mean", abs(global_mean - 1.0) < 1e-12,
      {"global_mean": global_mean})
check("unequal_update_mean_of_update_means_is_wrong",
      abs(artifact_mean - 1.4) < 1e-12, {"artifact": artifact_mean})

# Confirm the corrected source uses raw sums and divides once.
src = Path("independent-research/FCL-02-DIAGNOSTICS/scripts/train_sft_logging_fixed.py").read_text()
check("source_accumulates_raw_sum_then_divides",
      "ans_sum += loss_sum.item()  # raw sum" in src
      and "ans_sum / n_ans" in src
      and 'totals["answer_loss"] / max(1, totals["answer_targets"])' in src,
      {"source_check": True})

(ROOT / "logs" / "logging_fix_test.json").write_text(json.dumps(results, indent=2) + "\n")
print(f"ALL {len(results)} LOGGING TESTS PASSED")
