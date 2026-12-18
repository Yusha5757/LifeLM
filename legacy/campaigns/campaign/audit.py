"""Targeted asset discovery. Never opens corpora or unpickles arbitrary objects."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import zipfile

from .assets import APPROVED, MODEL_CONFIG, PROJECT, ROOT, authenticate, sha, tensor_digest

SKIP = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".agents", ".codex",
        ".aws", "raw_cache", "prepared_data", "kaggle_out", "FINAL-11H-EXPERIMENT"}
WEIGHT_EXTS = {".pt", ".pth", ".ckpt", ".safetensors", ".joblib", ".pickle", ".pkl", ".bin", ".npy", ".npz"}
CORE = {"Project Life LM v1", "Project Life LM v2", "Project v2 backup"}
NUMERIC_TABLE = re.compile(r"(?:^|[_./-])(model|weight|weights|embedding|embeddings|attention|ngram|bigram|trigram|transitions?)(?:$|[_./-])", re.I)
DOCS = {
    "v01-unigram": ("unigram", "Project Life LM v1/src/ngram.py", "Code-only implementation"),
    "v01-bigram": ("bigram", "Project Life LM v1/src/ngram.py", "Code-only implementation"),
    "v01-trigram": ("trigram", "Project Life LM v1/src/ngram.py", "Code-only implementation"),
    "v01-ngram-5": ("higher-order n-gram", "Project Life LM v1/src/ngram.py", "Code-only implementation"),
    "v01-numpy-attention": ("NumPy attention", "Project Life LM v1/src/attention.py", "Code-only implementation"),
}


def family(path):
    name = path.as_posix().lower()
    if path.suffix == ".joblib":
        return "scikit-learn logistic regression"
    if "week1/" in name or "char_model" in name:
        return "character MLP"
    if "week2/" in name or "single_head" in name:
        return "BPE single-head attention"
    if "int8" in name:
        return "dynamic INT8 Transformer"
    if "trainable.pt" in name or "step-048.pt" in name or "step-160.pt" in name:
        return "partial post-training state"
    if path.suffix in {".pt", ".pth", ".ckpt", ".zip"}:
        return "decoder-only Transformer candidate"
    return "unclassified"


def scan(project=PROJECT):
    parent = project.parent
    authenticate(project)
    prior = {}
    evidence = project / "independent-research/FINAL-MODEL-EVALUATION/raw_inventory.jsonl"
    for line in evidence.read_text().splitlines():
        row = json.loads(line)
        prior[row["path"]] = row
    files = []
    archive_members = []
    side_artifacts = []
    seen_files = {}
    import torch
    torch.set_num_threads(1)
    with torch.inference_mode():
        with torch.device("meta"):
            from lifelm_v02_week_3.transformer import LifeLMGPT
            signature = {k: list(v.shape) for k, v in LifeLMGPT(MODEL_CONFIG).state_dict().items()}
        for name in sorted(CORE):
            for directory, dirs, filenames in os.walk(parent / name):
                dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith("raw_"))
                for filename in sorted(filenames):
                    path = Path(directory) / filename
                    rel = path.relative_to(parent)
                    lower = path.name.lower()
                    if path.is_symlink():
                        continue
                    torch_container = path.suffix in {".pt", ".pth", ".ckpt"}
                    if path.suffix == ".zip":
                        if any(word in lower for word in ("data", "corpus", "sealed")):
                            continue
                        try:
                            with zipfile.ZipFile(path) as archive:
                                names = archive.namelist()
                                torch_container = any(n.endswith("/data.pkl") and n.count("/") == 1 for n in names)
                                for member in archive.infolist():
                                    if Path(member.filename).suffix in WEIGHT_EXTS and (
                                        Path(member.filename).suffix in {".pt", ".pth", ".ckpt", ".joblib", ".safetensors"}
                                        or NUMERIC_TABLE.search(member.filename)
                                    ):
                                        archive_members.append({"archive": str(rel), "member": member.filename,
                                                                "bytes": member.file_size, "crc32": f"{member.CRC:08x}"})
                        except (OSError, zipfile.BadZipFile):
                            pass
                    if path.suffix == ".json" and ("tokenizer" in lower or "vocab" in lower):
                        side_artifacts.append({"path": str(rel), "bytes": path.stat().st_size, "sha256": sha(path)})
                    if path.suffix not in WEIGHT_EXTS and not torch_container:
                        continue
                    if path.suffix in {".npy", ".npz", ".bin", ".pkl", ".pickle"} and not NUMERIC_TABLE.search(lower):
                        continue
                    with path.open("rb") as handle:
                        magic = handle.read(8)
                    fmt = ("ZIP container" if magic.startswith(b"PK\x03\x04") else
                           "NumPy NPY" if magic.startswith(b"\x93NUMPY") else
                           "pickle-like" if magic[:1] == b"\x80" else "opaque")
                    checksum = sha(path)
                    model_family = family(path)
                    hist = prior.get(str(path), {})
                    approval = next((k for k, (p, h) in APPROVED.items()
                                     if str(rel) == f"{project.name}/{p}" and checksum == h), None)
                    row = {"id": str(rel), "version": "0.1" if "joblib" == path.suffix[1:] else "0.2",
                           "week": 1 if model_family == "character MLP" else 2 if model_family == "BPE single-head attention" else None,
                           "historical_stage": hist.get("name"), "family": model_family, "format": fmt,
                           "bytes": path.stat().st_size, "sha256": checksum, "path": str(rel),
                           "tensor_sha256": None, "architecture": None, "parameter_count": None,
                           "tokenizer": None, "training": None, "vocabulary_size": None,
                           "context_capacity": None, "load_method": None, "evidence": str(rel),
                           "historical_metadata": {k: v for k, v in hist.get("metadata", {}).items()
                                                   if k in {"step", "progress", "kind", "attempt", "boundary", "tag"}},
                           "historical_metrics": None, "generation": False, "applicable_experiments": [],
                           "privacy": "private Kaggle input only, user-uploaded" if approval else "local only pending provenance/privacy clearance",
                           "approved_asset_id": approval, "status": "Unknown"}
                    if checksum in seen_files:
                        original = seen_files[checksum]
                        for field in ("tensor_sha256", "architecture", "parameter_count", "tokenizer",
                                      "vocabulary_size", "context_capacity", "load_method", "generation",
                                      "applicable_experiments"):
                            row[field] = original[field]
                        row.update(status="Duplicate checkpoint", duplicate_of=original["path"], source_status=original["status"])
                    elif path.suffix in {".joblib", ".pkl", ".pickle"}:
                        row["status"] = "Found but unsafe to load"
                    elif torch_container:
                        try:
                            ckpt = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
                            state = next((ckpt[k] for k in ("model", "model_state_dict", "state_dict")
                                          if k in ckpt and isinstance(ckpt[k], dict)), ckpt)
                            tensors = {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}
                            if not tensors:
                                raise ValueError("No tensor state in safe mapping")
                            config = ckpt.get("model_config", ckpt.get("config"))
                            if not isinstance(config, dict):
                                config = None
                            fields = ("vocab_size", "d_model", "num_heads", "transformer_blocks", "context_length",
                                      "embedding_dim", "context_size", "hidden_dim", "block_size")
                            config = {k: config[k] for k in fields if type(config.get(k)) is int} if config else {}
                            shapes = {k: list(v.shape) for k, v in tensors.items()}
                            matches = shapes == signature and all(config.get(k) == v for k, v in MODEL_CONFIG.items() if k != "context_length")
                            row.update(format="PyTorch ZIP (weights-only)", tensor_sha256=tensor_digest(tensors),
                                       architecture=config or None, parameter_count=sum(t.numel() for t in tensors.values()),
                                       vocabulary_size=config.get("vocab_size"), context_capacity=config.get("context_length"),
                                       load_method="torch.load(weights_only=True, mmap=True)")
                            if matches:
                                row.update(status="Found and loadable", generation=True,
                                           tokenizer=APPROVED["tokenizer"][1], applicable_experiments=["local Transformer scoring", "native generation"])
                            elif row["family"] in {"character MLP", "BPE single-head attention"}:
                                vocab = path.with_name("char_vocab.json" if row["family"] == "character MLP" else "bpe_tokenizer.json")
                                if vocab.is_file():
                                    row.update(status="Found and loadable", generation=True,
                                               tokenizer=sha(vocab), applicable_experiments=["local historical adapter"])
                                else:
                                    row["status"] = "Found but missing tokenizer or configuration"
                            else:
                                row["status"] = "Found but incompatible"
                            del ckpt, tensors, state
                        except Exception as error:
                            row.update(status="Found but unsafe to load" if "Weights only" in str(error) else
                                       "Found but incompatible", safe_load_error=type(error).__name__)
                    if not row["tensor_sha256"] and hist.get("file_sha256") == checksum:
                        row["historical_tensor_sha256"] = hist.get("weights_sha256")
                    seen_files.setdefault(checksum, row)
                    files.append(row)
    groups = defaultdict(list)
    for row in files:
        if row.get("tensor_sha256"):
            groups[row["tensor_sha256"]].append(row)
    for group in groups.values():
        if len(group) < 2:
            continue
        canonical = min(group, key=lambda row: (not bool(row["approved_asset_id"]),
                                                 (row["status"] != "Found and loadable" and row.get("source_status") != "Found and loadable"),
                                                 "/.kilo/" in row["path"], row["bytes"], row["path"]))
        if canonical["status"] == "Duplicate checkpoint":
            canonical["status"] = canonical.pop("source_status")
            canonical.pop("duplicate_of", None)
        for row in group:
            if row is not canonical:
                row.update(source_status=row.get("source_status", row["status"]), status="Duplicate checkpoint",
                           duplicate_of=canonical["path"])
    for path, row in prior.items():
        p = Path(path)
        if not p.is_relative_to(parent) or not p.is_file():
            files.append({"id": row["name"], "path": path, "family": "documented Transformer candidate",
                          "status": ("Documented but artifact missing" if p.is_relative_to(parent)
                                     else "Documented location outside project scan"),
                          "tensor_sha256": row.get("weights_sha256"), "sha256": row.get("file_sha256"),
                          "bytes": row.get("bytes"), "architecture": row.get("config"),
                          "evidence": str(evidence.relative_to(parent)), "privacy": "local historical evidence"})
    for key, (model_family, source, status) in DOCS.items():
        files.append({"id": key, "family": model_family, "evidence": source, "status": status,
                      "privacy": "local only", "version": "0.1"})
    return {"scope": str(parent), "project_folders": sorted(CORE),
            "status_counts": dict(Counter(row["status"] for row in files)),
            "tensor_duplicate_groups": sum(len(group) > 1 for group in groups.values()),
            "files": files, "archives_unextracted": archive_members, "tokenizers_and_vocabularies": side_artifacts}


def write_audit():
    result = scan()
    (ROOT / "MODEL_AND_CHECKPOINT_REGISTRY.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["status_counts"], sort_keys=True))
    print("Duplicate tensor groups", result["tensor_duplicate_groups"])
    print("Unextracted archive members", len(result["archives_unextracted"]))


if __name__ == "__main__":
    write_audit()
