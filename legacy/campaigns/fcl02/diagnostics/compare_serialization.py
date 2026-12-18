#!/usr/bin/env python3
"""Quantitative Q/A vs User/Assistant comparison from saved raw generations."""
import json
from pathlib import Path

ROOT = Path("independent-research/FCL-02-DIAGNOSTICS")
GEN = ROOT / "raw_generations"
MODELS = ["base", "blend", "arm_a_fcl01", "sft64"]


def load(model, ser):
    p = GEN / f"{model}_{ser}.jsonl"
    if not p.exists():
        return {}
    return {json.loads(l)["id"]: json.loads(l) for l in open(p)}


summary = {}
for model in MODELS:
    qa, ua = load(model, "qa"), load(model, "ua")
    if not qa or not ua:
        continue
    ids = sorted(set(qa) & set(ua))
    exact = sum(qa[i]["generated_token_ids"] == ua[i]["generated_token_ids"] for i in ids)
    crossed = [i for i in ids if qa[i]["category"] == "crossed_comprehension"]
    gold_sub_qa = sum(qa[i]["gold"].lower() in qa[i]["generation"].lower() for i in crossed)
    gold_sub_ua = sum(ua[i]["gold"].lower() in ua[i]["generation"].lower() for i in crossed)
    summary[model] = {
        "prompts": len(ids),
        "exact_sequence_agreement": exact,
        "exact_sequence_agreement_rate": exact / len(ids),
        "qa_mean_tokens": sum(qa[i]["n_generated"] for i in ids) / len(ids),
        "ua_mean_tokens": sum(ua[i]["n_generated"] for i in ids) / len(ids),
        "qa_eos_rate": sum(qa[i]["stopped_on_eos"] for i in ids) / len(ids),
        "ua_eos_rate": sum(ua[i]["stopped_on_eos"] for i in ids) / len(ids),
        "crossed_gold_substring_rate_qa": gold_sub_qa / len(crossed),
        "crossed_gold_substring_rate_ua": gold_sub_ua / len(crossed),
        "note": "substring rate is a descriptive signal only, not correctness",
    }
(ROOT / "evaluations" / "serialization_comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
