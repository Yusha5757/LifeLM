"""The frozen checkpoint allowlist and safe, read-only loading."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
APPROVED = {
    "final": ("FCL03_FINAL_RESULTS/fcl03_outputs/final_candidates/final.pt",
              "c098ffcc408ec9e200f608beae2ca3e0456431bbbd49f78b05a95ae01b0a068f"),
    "s075": ("independent-research/FCL-04-GPU/attachments/FCL04_S075_NATIVE.pt",
             "b9318ed66a004dc8ee2829fb093bc73b29bcf5bcd8b3a728597f639327181a31"),
    "base": ("LIFE_LM TRAINING/KAGGLE_FINAL_Training_for_real_this_Time/FINAL_KAGGLE_TRAINING_11hr/best_model.pt",
             "8e8f1ae077abeb1a9604f8bfe16239a4ffec9551844b72fd7cd6de4f0cb44de0"),
    "tokenizer": ("FCL05_R5_FINAL_RESULTS/fcl04-production/context-fixed-data/tokenizer.json",
                  "157139295bf7fc4c8e6251bc1517e1ca90ea1fe869956d67f3bf72bc429891ec"),
}
MODEL_CONFIG = {"vocab_size": 16384, "d_model": 640, "num_heads": 10,
                "transformer_blocks": 16, "context_length": 2048}
WEIGHTS = {
    "final": "ff70da84e4ef20b9e32e520cf3d0562a30a0a5bb062d174c6ea1941f2aa33290",
    "s075": "995bdcbad67ebe9f05dc37a006b8615019db4645b221916c8aff247115ca49bf",
}


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def stable_id(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def asset_path(root, key):
    root = Path(root)
    if (root / "assets").is_dir():
        return root / "assets" / (key + (".json" if key == "tokenizer" else ".pt"))
    return root / APPROVED[key][0]


def authenticate(root):
    result = {}
    for key, (_, expected) in APPROVED.items():
        path = asset_path(root, key)
        observed = sha(path)
        if observed != expected:
            raise ValueError(f"SHA-256 mismatch for {key}: {observed}")
        result[key] = {"sha256": observed, "bytes": path.stat().st_size}
    return result


def tensor_digest(state):
    # Same byte receipt as the project's FCL-03 checkpointing implementation.
    import torch
    h = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        t = tensor.detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def load(root, key, device="cpu", precision="fp32"):
    import torch
    from tokenizers import Tokenizer
    from lifelm_v02_week_3.transformer import LifeLMGPT

    if precision not in {"fp32", "fp16", "int8"}:
        raise ValueError(f"Unsupported precision {precision}")
    for name in (key, "tokenizer"):
        if sha(asset_path(root, name)) != APPROVED[name][1]:
            raise ValueError(f"Authentication failed for {name}")
    checkpoint = torch.load(asset_path(root, key), weights_only=True, map_location="cpu", mmap=True)
    config = checkpoint["model_config"]
    if any(config[k] != v for k, v in MODEL_CONFIG.items()):
        raise ValueError(f"Unexpected architecture for {key}")
    state = checkpoint["model"]
    if key in WEIGHTS and tensor_digest(state) != WEIGHTS[key]:
        raise ValueError(f"Unexpected tensor identity for {key}")
    model = LifeLMGPT(config)
    model.load_state_dict(state, strict=True)
    if sum(p.numel() for p in model.parameters()) != 99_631_744:
        raise ValueError("Unexpected parameter count")
    model.requires_grad_(False).eval()
    if precision == "int8":
        if device != "cpu":
            raise ValueError("Dynamic INT8 is a CPU experiment")
        from lifelm_v02_week_3.inference.quantization import quantize_model_dynamic
        model = quantize_model_dynamic(model)
    else:
        model.to(device=device, dtype=torch.float16 if precision == "fp16" else torch.float32)
    tokenizer = Tokenizer.from_file(str(asset_path(root, "tokenizer")))
    if tokenizer.get_vocab_size() != config["vocab_size"] or tokenizer.token_to_id("<|endoftext|>") != 0:
        raise ValueError("Unexpected tokenizer metadata")
    return model, tokenizer
