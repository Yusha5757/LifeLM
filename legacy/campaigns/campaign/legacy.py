"""Local-only historical adapters. Never import old scripts with top-level training."""
import json
import math
from pathlib import Path
import pickle
import sys
import time

from .assets import APPROVED, PROJECT, ROOT, asset_path, sha, tensor_digest
from .historical import extract_state, next_unit_evaluation, paired_inputs
from .store import Store, job_id, read_json, write_json
from .metrics import score


class Record:
    """Inert replacement for historical sklearn estimator objects."""


def read_logistic(path, expected):
    import numpy as np

    if sha(path) != expected:
        raise ValueError("Unexpected sklearn artifact hash")
    # The original dependency is pure Python; select its joblib module only.
    if "joblib" not in sys.modules:
        vendor = PROJECT.parent / "Project Life LM v1/.venv/Lib/site-packages"
        sys.path.insert(0, str(vendor))
        try:
            from joblib import numpy_pickle as jp
        finally:
            sys.path.pop(0)
    else:
        from joblib import numpy_pickle as jp

    numeric = {("numpy", "dtype"): np.dtype, ("numpy", "ndarray"): np.ndarray, ("numpy", "float64"): np.float64}
    for module in ("numpy._core.multiarray", "numpy.core.multiarray"):
        numeric[(module, "_reconstruct")] = np._core.multiarray._reconstruct
        numeric[(module, "scalar")] = np._core.multiarray.scalar

    class Nested(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) not in numeric:
                raise pickle.UnpicklingError(f"Unknown nested array global {module}.{name}")
            return numeric[module, name]

    class Array(jp.NumpyArrayWrapper):
        def read_array(self, unpickler, ensure_native_byte_order):
            if len(self.shape) > 2 or math.prod(self.shape) > 2_000_000 or self.subclass is not np.ndarray:
                raise pickle.UnpicklingError("Unexpected cached array layout")
            if self.dtype.hasobject:
                result = Nested(unpickler.file_handle).load()
                if type(result) is not np.ndarray or result.shape != self.shape or any(type(x) is not str for x in result.flat):
                    raise pickle.UnpicklingError("Unexpected nested object array")
                return result
            return super().read_array(unpickler, ensure_native_byte_order)

    allowed = numeric | {
        ("joblib.numpy_pickle", "NumpyArrayWrapper"): Array,
        ("sklearn.pipeline", "Pipeline"): Record,
        ("sklearn.preprocessing._encoders", "OneHotEncoder"): Record,
        ("sklearn.linear_model._logistic", "LogisticRegression"): Record,
    }

    class Restricted(jp.NumpyUnpickler):
        def find_class(self, module, name):
            if (module, name) not in allowed:
                raise pickle.UnpicklingError(f"Unknown joblib global {module}.{name}")
            return allowed[module, name]

    with path.open("rb") as file:
        if file.read(1) != b"\x80" or path.stat().st_size > 2_000_000:
            raise ValueError("Unexpected original joblib container")
        file.seek(0)
        pipe = Restricted(str(path), file, ensure_native_byte_order=True).load()
    steps = dict(pipe.steps)
    encoder, clf = steps["encoder"], steps["classifier"]
    categories = [list(map(str, x)) for x in encoder.categories_]
    symbols = list(map(str, clf.classes_))
    coeff, intercept = clf.coef_, clf.intercept_
    if (encoder.handle_unknown != "ignore" or getattr(encoder, "drop_idx_", None) is not None
        or clf.solver != "saga" or coeff.shape != (len(symbols), sum(map(len, categories)))
        or intercept.shape != (len(symbols),) or not np.isfinite(coeff).all() or not np.isfinite(intercept).all()
        or any(len(s) != 1 for s in symbols + [s for subset in categories for s in subset])):
        raise ValueError("Unexpected logistic classifier or encoder semantics")
    # Evaluation ids represent characters, including unseen characters in conditioning.
    alphabet = tuple(dict.fromkeys(symbols + [s for subset in categories for s in subset]))
    ids = {s: i for i, s in enumerate(alphabet)}
    feature = []
    start = 0
    for values in categories:
        feature.append({ids[s]: start+i for i, s in enumerate(values)})
        start += len(values)
    def predict(context):
        scores = intercept.copy()
        for mapping, token in zip(feature, context):
            if token in mapping:
                scores += coeff[:, mapping[token]]
        scores -= np.logaddexp.reduce(scores)
        return np.pad(scores, (0, len(alphabet)-len(symbols)), constant_values=-np.inf)
    return predict, lambda text: [ids.get(x, -1) for x in text], lambda out: "".join(alphabet[x] for x in out), len(feature), coeff.size + intercept.size


def model_for(row, known):
    import torch
    from tokenizers import Tokenizer
    from lifelm_v02.model import CharMLP
    from lifelm_v02.single_head_lm import SingularheadBPELM
    from lifelm_v02_week_3.transformer import LifeLMGPT
    from lifelm_v02_week_3.inference.quantization import load_quantized_model

    path = PROJECT.parent / row["path"]
    family = row["family"]
    if family not in {"character MLP", "BPE single-head attention", "dynamic INT8 Transformer"} and not path.name=="trainable.pt":
        state, config = extract_state(row, path)
        model = LifeLMGPT(config)
        model.load_state_dict(state, strict=True)
        return model.requires_grad_(False).eval(), None, tensor_digest(state), None
    if sha(path) != row["sha256"]:
        raise ValueError("Local asset hash mismatch")
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if path.name == "trainable.pt":
        parent = known.get(saved.get("parent_sha256"))
        if not parent or set(saved) != {"updated", "config", "parent_sha256", "step"}:
            raise ValueError("Unverified overlay parent or schema")
        state, cfg = extract_state(parent, PROJECT.parent / parent["path"])
        patch = saved["updated"]
        if cfg != saved["config"] or not patch or any(
            key not in state or value.dtype != state[key].dtype or value.shape != state[key].shape
            or not bool(torch.isfinite(value).all()) for key, value in patch.items()
        ):
            raise ValueError("Overlay schema or tensor contents mismatch")
        state = state | patch
        model = LifeLMGPT(cfg)
        model.load_state_dict(state, strict=True)
        return model.requires_grad_(False).eval(), None, tensor_digest(state), None
    if family == "dynamic INT8 Transformer":
        backend = saved["backend"]
        if backend not in torch.backends.quantized.supported_engines:
            raise ValueError(f"Required quantized backend unavailable: {backend}")
        torch.backends.quantized.engine = backend
        if saved["tokenizer_sha256"] != APPROVED["tokenizer"][1]:
            raise ValueError("Quantized tokenizer mismatch")
        return load_quantized_model(path, LifeLMGPT), None, row["tensor_sha256"], backend
    if family == "character MLP":
        vocab, dim = saved["embedding.weight"].shape
        hidden, width = saved["hidden_layer.weight"].shape
        size = width // dim
        model = CharMLP(vocab, size, dim, hidden)
        model.load_state_dict(saved, strict=True)
        vpath = path.with_name("char_vocab.json")
        if sha(vpath) != row["tokenizer"]:
            raise ValueError("Historical character vocabulary hash mismatch")
        data = json.loads(vpath.read_text())
        stoi = data["stoi"]
        itos = {index: symbol for symbol, index in stoi.items()}
        encode = lambda text: [stoi.get(sym, data["unk_id"]) for sym in text]
        decode = lambda ids: "".join(itos.get(i, "�") for i in ids)
    else:
        model = SingularheadBPELM(**saved["config"])
        model.load_state_dict(saved["model_state_dict"], strict=True)
        size = model.context_length
        tpath = path.with_name("bpe_tokenizer.json")
        if sha(tpath) != row["tokenizer"]:
            raise ValueError("Historical BPE tokenizer hash mismatch")
        tokenizer = Tokenizer.from_file(str(tpath))
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
        decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
    return model.requires_grad_(False).eval(), (encode, decode, size), row["tensor_sha256"], None


def transformer_probe(model, tokenizer, *, short=False, generation_enabled=True):
    import torch
    from .generation import generate_batch, native_reference
    from .scoring import text_score

    texts, gallery = paired_inputs(short)
    records = []
    for i, text in enumerate(texts):
        start = time.perf_counter()
        row = text_score(model, tokenizer, text)
        n = row["teacher_forced_tokens"]
        records.append({"kind": "text", "item_id": f"text-{i}", "scored_units": n, "ppl": row["ppl"],
                        "nll_nats": -row["sum_logp"], "cross_entropy": -row["sum_logp"]/n,
                        "prediction_accuracy": sum(row["top1"])/n, "bpb": row["bpb"], "bpc": row["bits_per_character"],
                        "seconds": time.perf_counter()-start, "forward_flops": row["analytic_forward_flops"],
                        "comparability_group": "frozen BPE/explicit document BOS"})
    for item in gallery if generation_enabled else ():
        for seed in ([None] if short else [None, 42, 1337]):
            prefix = "Question: " + item["prompt"] + "\nAnswer:"
            ids = tokenizer.encode(prefix).ids
            settings = {"effective_context":model.config["context_length"], "max_new_tokens":8 if short else 32,
                        "temperature":0 if seed is None else .7, "top_p":1., "repetition_penalty":1.0,
                        "repetition_guard":False}
            start = time.perf_counter()
            tokens, stop = native_reference(model, tokenizer, ids, settings, seed=seed or 42)
            text = tokenizer.decode(tokens)
            records.append({"kind":"generation", "item_id":item["id"], "prompt":item["prompt"], "text":text, "seed":seed,
                            "seconds":time.perf_counter()-start, "stop":stop, "natural_eos_applicable":True,
                            "score":score(text,item,stop,tokens,"natural" if stop=="eos" else None)})
    return records


def local_ladder(out, limit=None):
    import resource
    import torch
    from tokenizers import Tokenizer

    torch.set_num_threads(4)
    data = read_json(ROOT / "MODEL_AND_CHECKPOINT_REGISTRY.json")["files"]
    known = {r["sha256"]: r for r in data if r.get("sha256") and r["status"] == "Found and loadable"}
    tokenizer = Tokenizer.from_file(str(asset_path(PROJECT, "tokenizer")))
    if sha(asset_path(PROJECT, "tokenizer")) != APPROVED["tokenizer"][1]:
        raise ValueError("Frozen tokenizer hash mismatch")
    store = Store(out, reserve=64*1024**2)
    entries = [r for r in data if r.get("coverage_expansion", {}).get("route") == "local_cpu"]
    entries.sort(key=lambda r: (r["family"] not in {"scikit-learn logistic regression", "character MLP", "BPE single-head attention"},r["path"]))
    if limit:
        entries = entries[:limit]
    already = {r.get("tensor_sha256") or r.get("historical_tensor_sha256") for r in data
               if r.get("coverage_expansion",{}).get("route") in {"expanded_kaggle","core_kaggle"}}
    with torch.inference_mode():
        for row in entries:
            job = {"kind":"local_ladder", "category":"historical_local", "checkpoint": row["path"],"sha256":row["sha256"]}
            job["id"] = job_id(job)
            if job["id"] in store.index:
                continue
            try:
                start = time.perf_counter()
                if row["family"] == "scikit-learn logistic regression":
                    pred,enc,dec,context,count = read_logistic(PROJECT.parent / row["path"],row["sha256"])
                    identity = row["sha256"]
                    recordings = next_unit_evaluation(pred,enc,dec,context)
                else:
                    model, adapter, identity, backend = model_for(row, known)
                    count = sum(p.numel() for p in model.parameters()) if backend is None else row.get("parameter_count")
                    if identity in already:
                        store.commit(job,[],{"reason":"duplicate resolved tensor identity","tensor_sha256":identity},"skipped")
                        continue
                    if adapter:
                        enc,dec,context = adapter
                        def predict(ids):
                            out = model(torch.tensor([ids]))
                            return out.reshape(-1,out.shape[-1])[-1].log_softmax(0).numpy()
                        recordings = next_unit_evaluation(predict,enc,dec,context,warmup="An original synthetic document begins here. ")
                    else:
                        recordings = transformer_probe(model,tokenizer,short=True)
                    del model
                already.add(identity)
                store.commit(job,recordings,{"tensor_sha256":identity,"parameters":count,"source_bytes":row["bytes"],
                             "seconds":time.perf_counter()-start,"process_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
            except Exception as error:
                store.commit(job,[],{"reason":f"{type(error).__name__}: {error}"},"failed")
    numpy_attention_receipt(store.root)
    store.snapshot()
    from .expansion_report import local_gallery
    local_gallery(store)


def numpy_attention_receipt(out):
    """Run the v0.1 demo equations on approved symbols, with no private vocabulary read."""
    import numpy as np
    sequence = "attention"
    vocab = sorted(set(sequence))
    ids = [vocab.index(c) for c in sequence]
    rng = np.random.default_rng(42)
    table = rng.normal(size=(len(vocab),4))
    x = table[ids].copy()
    x[:,0] += np.arange(len(ids))/max(len(ids)-1,1)
    q,k,v = (x @ rng.normal(size=(4,4)) for _ in range(3))
    logits = np.tril(q@k.T/2) + np.triu(np.full((len(ids),len(ids)),-np.inf),k=1)
    shifted = np.exp(logits-logits.max(axis=1,keepdims=True))
    weights = shifted/shifted.sum(axis=1,keepdims=True)
    assert np.allclose(weights.sum(axis=1),1) and np.all(np.triu(weights,k=1)==0)
    write_json(Path(out)/"NUMPY_ATTENTION_DIAGNOSTIC.json",
               {"sequence":sequence,"seed":42,"embedding_dim":4,"attention":weights.tolist(),
                "context_vectors":(weights@v).tolist(),"passed_causal_mask":True,
                "evidence":"Original NumPy example equations reproduced on a synthetic vocabulary; no trained LM head exists."})
