"""Opt-in local historical inference and resource evidence. No private dataset reads."""
from collections import Counter
import json
import math
from pathlib import Path

from .assets import APPROVED, PROJECT, ROOT, asset_path, sha
from .data import COMMON_TEXT, GOLDEN_TEXT
from .metrics import bpb, score
from .store import write_json


def reconstruct():
    pre = PROJECT / "LIFE_LM TRAINING/KAGGLE_FINAL_Training_for_real_this_Time/FINAL_KAGGLE_TRAINING_11hr"
    final = PROJECT / "FCL03_FINAL_RESULTS/fcl03_outputs/reports/final_summary.json"
    evaluation = PROJECT / "independent-research/FINAL-MODEL-EVALUATION/audit_results.json"
    rows = []
    inputs = (("Kaggle base status", pre / "status.json"), ("FCL-03 final progress", final),
              ("FCL-04 historical exposure audit", evaluation))
    for name, path in inputs:
        if not path.is_file():
            rows.append({"identity": name, "classification": "unknown", "reason": "Evidence file absent"})
            continue
        data = json.loads(path.read_text())
        if path == final:
            data = data.get("progress", {})
        elif path == evaluation:
            data = {"campaign_reported_wall_seconds": data.get("campaign", {}).get("kaggle_wall_seconds_reported"),
                    "retained_updates_reported": data.get("campaign", {}).get("reported_retained_updates"),
                    "r5_only": data.get("exposure", {}).get("r5_only_attempts_241_400"),
                    "whole_lineage_prefix_400": data.get("exposure", {}).get("production_prefixes_in_checkpoint_lineage", {}).get("400")}
        else:
            data = {k: v for k, v in data.items() if isinstance(v, (int, float, bool)) and not k.endswith("id")}
        rows.append({"identity": name, "classification": "reconstructed", "values": data,
                     "source": str(path.relative_to(PROJECT)), "source_sha256": sha(path)})
    path = pre / "metrics.jsonl"
    if path.is_file():
        names = Counter()
        last = {}
        with path.open() as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except (ValueError, TypeError):
                    continue
                names.update(row.keys())
                for key, value in row.items():
                    if isinstance(value, (float, int)) and math.isfinite(value):
                        last[key] = value
        rows.append({"identity": "Kaggle base metrics last observed fields", "classification": "reconstructed",
                     "source": str(path.relative_to(PROJECT)), "source_sha256": sha(path),
                     "last_values": last, "field_presence": dict(names)})
    legacy = PROJECT.parent / "Project Life LM v1/outputs/metrics/final_test_results.json"
    archived_metrics = {"v01_final_test": {"source": "Project Life LM v1/outputs/metrics/final_test_results.json",
                     "source_sha256": sha(legacy), "classification": "measured archived aggregate",
                     "values": json.loads(legacy.read_text())}} if legacy.is_file() else {}
    return {"runs": rows, "archived_metrics": archived_metrics, "historical_board_power": "unknown", "historical_cpu_energy": "unknown",
            "financial_usage": "unknown", "human_hours": "unknown", "ai_assistance_usage": "unknown",
            "aggregation": "Receipts are reported separately because overlapping checkpoint lineages and retries share earlier work."}


def evaluate_local(out, limit=None):
    import torch
    from tokenizers import Tokenizer
    from lifelm_v02.model import CharMLP
    from lifelm_v02.single_head_lm import SingularheadBPELM
    from lifelm_v02_week_3.transformer import LifeLMGPT
    from .scoring import text_score
    from .worker import generated
    from .search import BASELINE
    from .store import Store, job_id

    torch.set_num_threads(4)
    registry = json.loads((ROOT / "MODEL_AND_CHECKPOINT_REGISTRY.json").read_text())
    latest_tokenizer = Tokenizer.from_file(str(asset_path(PROJECT, "tokenizer")))
    store = Store(out, reserve=64 * 1024**2)
    eligible = [row for row in registry["files"] if row["status"] == "Found and loadable"]
    eligible.sort(key=lambda row: (row["family"] not in {"character MLP", "BPE single-head attention"},
                                   not bool(row["approved_asset_id"]), row["path"]))
    if limit is not None:
        eligible = eligible[:limit]
    for entry in eligible:
        job = {"kind": "historical_local", "category": "historical_local", "checkpoint": entry["path"], "sha256": entry["sha256"]}
        job["id"] = job_id(job)
        if job["id"] in store.index:
            continue
        path = PROJECT.parent / entry["path"]
        try:
            if sha(path) != entry["sha256"]:
                raise ValueError("Local artifact hash mismatch")
            checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            if entry["family"] == "character MLP":
                model_state = checkpoint
                vocab, dim = model_state["embedding.weight"].shape
                hidden, width = model_state["hidden_layer.weight"].shape
                capacity = width // dim
                model = CharMLP(vocab, capacity, dim, hidden)
                vocabulary = json.loads(path.with_name("char_vocab.json").read_text())
                stoi = vocabulary["stoi"]
                itos = {index: symbol for symbol, index in stoi.items()}
                unknown = vocabulary.get("unk_id", 0)
                encode = lambda text: [stoi.get(c, unknown) for c in text]
                decode = lambda ids: "".join(itos.get(i, "�") for i in ids)
            elif entry["family"] == "BPE single-head attention":
                model_state = checkpoint["model_state_dict"]
                model = SingularheadBPELM(**checkpoint["config"])
                capacity = model.context_length
                tokenizer = Tokenizer.from_file(str(path.with_name("bpe_tokenizer.json")))
                encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
                decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
            else:
                config = checkpoint["model_config"]
                model_state = checkpoint["model"]
                model = LifeLMGPT(config)
            model.load_state_dict(model_state, strict=True)
            model.requires_grad_(False).eval()
            with torch.inference_mode():
                if entry["family"] in {"character MLP", "BPE single-head attention"}:
                    def result(context):
                        out = model(torch.tensor([context]))
                        return out[0] if out.ndim == 2 else out[0, -1]
                    records = []
                    for text in COMMON_TEXT:
                        ids = encode(text)
                        start = capacity if entry["family"] == "character MLP" else 1
                        losses = []
                        for position in range(start, len(ids)):
                            logits = result(ids[max(0, position-capacity):position])
                            losses.append(-float(logits.log_softmax(-1)[ids[position]]))
                        roundtrip = decode(ids) == text
                        consumed = len(decode(ids[start:]).encode()) if roundtrip else 0
                        records.append({"text": text, "units": len(losses), "nll": losses, "prefix_units_excluded": start,
                                        "evaluated_bytes": consumed, "tokenizer_roundtrip": roundtrip,
                                        "bpb": bpb(sum(losses), consumed), "cross_tokenizer_comparable": False})
                    for prompt in GOLDEN_TEXT:
                        for seed in (None, 42, 1337, 1729):
                            ids = encode(prompt)
                            start = len(ids)
                            if entry["family"] == "character MLP" and len(ids) < capacity:
                                continue
                            rng = torch.Generator().manual_seed(seed or 0)
                            for _ in range(16):
                                logits = result(ids[-capacity:])
                                choice = logits.argmax() if seed is None else torch.multinomial((logits/.7).softmax(-1), 1, generator=rng)
                                ids.append(int(choice))
                            text = decode(ids[start:])
                            records.append({"prompt": prompt, "seed": seed, "generated": text,
                                            "token_ids": ids[start:], "score": score(text, {"prompt": prompt}, "max_tokens", ids[start:])})
                else:
                    records = [text_score(model, latest_tokenizer, text) | {"text": text} for text in COMMON_TEXT]
                    from lifelm_v02_week_3.inference.engine import generate_ids
                    for prompt in GOLDEN_TEXT[:2]:
                        for seed in (None, 42, 1337, 1729):
                            input_ids = latest_tokenizer.encode(prompt).ids
                            ids, stop = generate_ids(model, input_ids, max_new_tokens=12, temperature=0 if seed is None else .7,
                                                     top_p=1, seed=seed or 42, vocab_size=16384, use_optimized=True,
                                                     context_length=config["context_length"])
                            text = latest_tokenizer.decode(ids)
                            records.append({"prompt": prompt, "seed": seed, "generated": text, "token_ids": ids,
                                            "score": score(text, {"prompt": prompt}, stop, ids)})
            store.commit(job, records, {"tensor_sha256": entry["tensor_sha256"], "tokenizer": entry["tokenizer"]})
        except Exception as error:
            store.commit(job, [], {"reason": f"{type(error).__name__}: {error}"}, "failed")
    store.snapshot()


if __name__ == "__main__":
    write_json(ROOT / "HISTORICAL_RESOURCE_EVIDENCE.json", reconstruct())
