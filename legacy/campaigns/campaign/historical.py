"""Authenticate, route, and evaluate unique historical checkpoint identities."""
from collections import Counter
from contextlib import nullcontext
import json
import math
from pathlib import Path
import resource
import time

from .assets import APPROVED, MODEL_CONFIG, PROJECT, ROOT, asset_path, sha, tensor_digest
from .metrics import bpb, score

# Fourteen additions span pretraining, initial SFT, ablations, recovery and retention boundaries.
UPLOAD_SELECT = [
    ("early_pretrain", "/LIFE_LM TRAINING/best_model.pt"),
    ("colab_pretrain", "/LIFE_LM_TRAIN_COLLAB_3_4hr/best_model.pt"),
    ("pretrain_last", "/FINAL_KAGGLE_TRAINING_11hr/latest.pt"),
    ("s512_first", "S512"),
    ("s512_late", "S512 attempt32"),
    ("foundation_lora", "Foundation"),
    ("signed_quantity", "Signed"),
    ("fcl01_arm_a", "ArmA"),
    ("fcl01_arm_b_cpt", "ArmB CPT"),
    ("fcl01_arm_b_final", "ArmB Final"),
    ("fcl02_sft64", "SFT64"),
    ("fcl03_rolling_7750", "F3 rolling 7750"),
    ("fcl04_a240", "A240 milestone"),
    ("fcl04_a400", "A400"),
]
INVENTORY = "HISTORICAL_EVALUATION_PLAN.json"


def extract_state(row, path):
    import numpy as np
    import torch

    if sha(path) != row["sha256"]:
        raise ValueError("Historical source file identity differs from registry")
    scope = nullcontext()
    if row.get("safe_load_error") == "UnpicklingError":
        allowed = {
            "numpy.ndarray": np.ndarray,
            "numpy._core.multiarray._reconstruct": np._core.multiarray._reconstruct,
            "numpy.dtype": np.dtype,
        }
        actual = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
        if not actual <= allowed.keys() or not row.get("historical_tensor_sha256"):
            raise ValueError("Recovery pickle globals differ from authenticated NumPy RNG format")
        scope = torch.serialization.safe_globals([*(allowed[name] for name in actual),
                                                 type(np.dtype("uint32"))])
    with scope:
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = saved["model"]
    config = saved["model_config"]
    identity = row.get("tensor_sha256") or row.get("historical_tensor_sha256")
    if tensor_digest(state) != identity or any(config[k] != v for k, v in MODEL_CONFIG.items() if k != "context_length"):
        raise ValueError("Historical tensors or architecture did not match approved evidence")
    if not 1 < config["context_length"] <= 2048:
        raise ValueError("Unsupported historical context")
    return state, {key: config[key] for key in MODEL_CONFIG}


def select(registry):
    items = registry["files"]
    selected = {}
    for name, suffix in UPLOAD_SELECT:
        candidates = [r for r in items if r.get("historical_stage") == suffix or r.get("path", "").endswith(suffix)]
        if len(candidates) != 1:
            raise ValueError(f"Historical selection {name} matched {len(candidates)} sources")
        selected[candidates[0]["id"]] = name
    known = {r["tensor_sha256"] for r in items if r.get("tensor_sha256") and r["status"] == "Found and loadable"}
    for row in items:
        identity = row.get("historical_tensor_sha256")
        if not identity or row.get("safe_load_error") != "UnpicklingError":
            continue
        if identity in known:
            row["coverage_resolution"] = "Duplicate tensors according to prior authenticated receipt"
        else:
            try:
                _, config = extract_state(row, PROJECT.parent / row["path"])
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, __import__("pickle").UnpicklingError) as error:
                row["coverage_resolution"] = f"Restricted NumPy RNG recovery failed: {type(error).__name__}"
                continue
            row["coverage_resolution"] = "Recovered with scoped weights-only NumPy RNG allowlist and matched tensor hash"
            row["architecture"] = config
            row["context_capacity"] = config["context_length"]
            known.add(identity)
    return selected


def confirm_lora_alias(row, by_path):
    """Verify the documented native publication merge, within its original tolerance."""
    import torch
    path = PROJECT.parent / row["path"]
    native_path = path.with_name("native.pt")
    candidate = by_path[str(native_path.relative_to(PROJECT.parent))]
    publication = json.loads(path.with_name("publication.json").read_text())
    receipt = publication["record"]
    if (not publication.get("matching_boundary") or receipt["recovery_sha256"] != row["sha256"]
        or receipt["native_sha256"] != candidate["sha256"] or sha(path) != row["sha256"]):
        raise ValueError("Published recovery/native boundary evidence differs")
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    native, _ = extract_state(candidate, native_path)
    if (saved["boundary"] != receipt["boundary"] or saved["identity"] != receipt["identity"]
        or saved["success"] != receipt["successful"]):
        raise ValueError("Recovery metadata differs from committed native publication")
    with torch.inference_mode():
        data = saved["model"]
        for name, weight in native.items():
            if name in data:
                torch.testing.assert_close(weight,data[name],rtol=0,atol=0)
            else:
                prefix = name.removesuffix(".weight")
                actual = data[prefix+".base.weight"] + 2*(data[prefix+".up"] @ data[prefix+".down"])
                torch.testing.assert_close(weight,actual,rtol=2e-6,atol=3e-7)
    return candidate["path"]


def assignment(row, selected):
    if row.get("approved_asset_id"):
        return "core_kaggle", row["approved_asset_id"], "Original authenticated campaign asset"
    if row["id"] in selected:
        return "expanded_kaggle", selected[row["id"]], "Stage-spanning weights-only export with independently confirmed tokenizer"
    status, family = row["status"], row["family"]
    if status == "Duplicate checkpoint" or row.get("coverage_resolution", "").startswith("Duplicate"):
        return "excluded", None, "Matching weight or model identity already covered by its canonical asset"
    if family == "scikit-learn logistic regression":
        return "local_cpu", Path(row["path"]).stem, "Restricted coefficient reader; fitted artifact and vocabulary stay local"
    if family in {"character MLP", "BPE single-head attention", "dynamic INT8 Transformer"}:
        return "local_cpu", row["id"], "CPU-oriented inference using native architecture, tokenizer, or matching quantized backend"
    if status == "Found and loadable" or row.get("coverage_resolution", "").startswith("Recovered"):
        return "local_cpu", row["id"], "Unique complete checkpoint assigned a bounded CPU probe to stay inside ZIP and GPU budgets"
    if status == "Code-only implementation":
        if family == "NumPy attention":
            return "local_diagnostic", row["id"], "Original seeded equations checked on approved symbols; no trained prediction head"
        return "archived_only", row["id"], "Frozen transition tables absent; archived evidence only without reconstructing model counts"
    if row.get("path", "").endswith("/trainable.pt"):
        return "local_cpu", row["id"], "Evaluate documented in-memory overlay only if exact parent and tensor schema authenticate"
    if family == "partial post-training state" or "recovery.pt" in row.get("path", ""):
        return "excluded", None, "Partial weights or adapter wrapper lacks a verified complete native reconstruction recipe for this receipt"
    return "excluded", None, row.get("coverage_resolution", status)


def prepare():
    from .store import read_json, write_json
    registry_path = ROOT / "MODEL_AND_CHECKPOINT_REGISTRY.json"
    registry = read_json(registry_path)
    selected = select(registry)
    public = []
    by_path = {r["path"]:r for r in registry["files"] if r.get("path")}
    for row in registry["files"]:
        if row["status"]=="Found but incompatible" and row.get("path","").endswith("/recovery.pt"):
            try:
                row["coverage_alias_of"] = confirm_lora_alias(row, by_path)
                row["coverage_resolution"] = "Duplicate native publication verified from the original LoRA merge formula"
            except (KeyError, ValueError, RuntimeError, AssertionError, OSError) as error:
                row["coverage_resolution"] = f"LoRA recovery merge could not be authenticated: {type(error).__name__}"
        if row["family"] == "character MLP" and row["status"] == "Found and loadable":
            local = PROJECT.parent / row["path"]
            recorded = row.get("tokenizer")
            vocab = local.with_name("char_vocab.json")
            if recorded != sha(vocab):
                alternates = [PROJECT.parent / alt["path"] for alt in registry["files"]
                              if alt.get("tensor_sha256")==row["tensor_sha256"] and alt.get("tokenizer")==recorded]
                original = next(path.with_name("char_vocab.json") for path in alternates
                                if sha(path.with_name("char_vocab.json"))==recorded)
                if json.loads(original.read_bytes()) != json.loads(vocab.read_bytes()):
                    raise ValueError("Character vocabulary changes more than serialization")
                row["previous_tokenizer_file_sha256"] = recorded
                row["tokenizer"] = sha(vocab)
                row["coverage_resolution"] = "Canonical vocabulary JSON has identical symbol-to-index data to the verified backup"
        location, job, reason = assignment(row, selected)
        row["coverage_expansion"] = {"route": location, "evaluation_id": job, "reason": reason}
        if location in {"core_kaggle", "expanded_kaggle"}:
            public.append({"id": job, "family": row["family"], "source_sha256": row["sha256"],
                           "tensor_sha256": row.get("tensor_sha256") or row.get("historical_tensor_sha256"),
                           "context_capacity": row.get("context_capacity"), "parameters": row.get("parameter_count") or 99631744,
                           "tokenizer_sha256": APPROVED["tokenizer"][1], "route": location})
    write_json(registry_path, registry)
    write_json(ROOT / INVENTORY, {"version": 1, "models": public})


def public_inventory(root=None):
    paths = ([Path(root) / INVENTORY] if root else []) + [ROOT / INVENTORY]
    for path in paths:
        if path.is_file():
            return json.loads(path.read_text())["models"]
    return []


def additional(root):
    rows = public_inventory(root)
    return [r for r in rows if r["route"] == "expanded_kaggle"]


def export_sources(stage):
    import torch
    from .store import read_json
    registry = read_json(ROOT / "MODEL_AND_CHECKPOINT_REGISTRY.json")
    for row in registry["files"]:
        assignment = row.get("coverage_expansion", {})
        if assignment.get("route") != "expanded_kaggle":
            continue
        name = assignment["evaluation_id"]
        state, config = extract_state(row, PROJECT.parent / row["path"])
        path = Path(stage) / f"{name}.pt"
        try:
            # Canonical primitive config, exact tensors and tensor identity only.
            with path.open("wb") as handle:
                torch.save({"model": state, "model_config": config}, handle)
            yield f"assets/history/{name}.pt", path
        finally:
            path.unlink(missing_ok=True)


def load_additional(root, key, device):
    import torch
    from tokenizers import Tokenizer
    from lifelm_v02_week_3.transformer import LifeLMGPT

    root = Path(root)
    match = next(r for r in additional(root) if r["id"] == key)
    if (root / "assets").is_dir():
        manifest = json.loads((root / "KAGGLE_UPLOAD_MANIFEST.json").read_text())
        name = f"assets/history/{key}.pt"
        digest = next(r["sha256"] for r in manifest["files"] if r["path"] == name)
        path = root / name
        if sha(path) != digest:
            raise ValueError("Historical package member failed authentication")
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if set(saved) != {"model", "model_config"} or tensor_digest(saved["model"]) != match["tensor_sha256"]:
            raise ValueError("Historical export does not match tensor receipt")
        state, config = saved["model"], saved["model_config"]
    else:
        registry = json.loads((ROOT / "MODEL_AND_CHECKPOINT_REGISTRY.json").read_text())
        row = next(r for r in registry["files"] if r.get("coverage_expansion", {}).get("evaluation_id") == key)
        state, config = extract_state(row, PROJECT.parent / row["path"])
    model = LifeLMGPT(config)
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval().to(device)
    tokenizer_path = asset_path(root, "tokenizer")
    if sha(tokenizer_path) != match["tokenizer_sha256"]:
        raise ValueError("Historical tokenizer failed authentication")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return model, tokenizer


def paired_inputs(short=False):
    from .data import COMMON_TEXT
    gallery = [
        {"id": "definition", "prompt": "What is the name for a matrix with the same number of rows and columns?",
         "answer": "square matrix", "kind": "exact", "task": "definition"},
        {"id": "arithmetic", "prompt": "What is 12 minus 5? Return the number only.",
         "answer": "7", "kind": "numeric", "task": "arithmetic"},
        {"id": "context", "prompt": "Arlo's key is copper. Ena's key is silver. What color is Ena's key?",
         "answer": "silver", "kind": "exact", "task": "context"},
        {"id": "continuation", "prompt": "A cyclist stopped at the foot of the hill and",
         "answer": None, "kind": "exact", "task": "continuation"},
    ]
    return COMMON_TEXT[:1] if short else COMMON_TEXT, gallery[:1] if short else gallery


def next_unit_evaluation(predict, encode, decode, capacity, *, short=False, probabilistic=True, warmup=None):
    """Evaluate character, early BPE and scikit-learn adapters using their native prediction units."""
    import numpy as np
    texts, gallery = paired_inputs(short)
    records = []
    for i, text in enumerate(texts):
        ids = encode(text)
        prefix = min(capacity, len(ids))
        losses, correct, unsupported = [], 0, 0
        clock = time.perf_counter()
        for end in range(prefix, len(ids)):
            logp = predict(ids[end-capacity:end])
            try:
                target = int(ids[end])
                if target < 0 or target >= len(logp) or not np.isfinite(logp[target]):
                    raise ValueError("Unsupported target")
                losses.append(-float(logp[target]))
                correct += int(np.argmax(logp) == target)
            except (IndexError, ValueError):
                unsupported += 1
        evaluated = text[len(decode(ids[:prefix])):] if decode(ids) == text else ""
        nll = sum(losses)
        bytes_ = len(evaluated.encode()) if not unsupported else 0
        records.append({"kind": "text", "item_id": f"text-{i}", "scored_units": len(losses), "unsupported": unsupported,
                        "prefix_units": prefix, "nll_nats": nll, "cross_entropy": nll / len(losses) if losses else None,
                        "ppl": math.exp(nll/len(losses)) if losses else None, "prediction_accuracy": correct / max(1, len(losses)+unsupported),
                        "bpb": bpb(nll, bytes_), "bpc": bpb(nll, len(evaluated)) if bytes_ else None,
                        "seconds": time.perf_counter()-clock, "comparable_bpb_group": None})
    for item in gallery:
        for seed in ([None] if short else [None, 42, 1337]):
            prefix = "Question: " + item["prompt"] + "\nAnswer:"
            ids = encode(prefix)
            if len(ids) < capacity and warmup:
                ids = encode(warmup) + ids
            if len(ids) < capacity:
                continue
            rng = np.random.default_rng(seed)
            tokens = []
            clock = time.perf_counter()
            for _ in range(8 if short else 32):
                logp = predict((ids+tokens)[-capacity:])
                next_ = np.argmax(logp) if seed is None else rng.choice(len(logp), p=np.exp(logp)/np.exp(logp).sum())
                tokens.append(int(next_))
            text = decode(tokens)
            records.append({"kind": "generation", "item_id": item["id"], "prompt": item["prompt"], "text": text,
                            "seed": seed, "seconds": time.perf_counter()-clock, "natural_eos_applicable": False,
                            "score": score(text, item, "fixed_token_budget", tokens)})
    return records


if __name__ == "__main__":
    prepare()
