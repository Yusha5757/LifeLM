"""Use read-only package members and cryptographic pins from the existing release."""
import io
import json
from pathlib import Path

from .evidence import Input, digest

CODE = Path(__file__).resolve().parents[1]
PIN_PATH = Path(__file__).with_name("input_pins.json")


class Models:
    def __init__(self, path):
        self.pins = json.loads(PIN_PATH.read_text())
        self.source = Input(path)
        self.models = {r["id"]: r for r in self.pins["models"]}
        self.files = self.pins["files"]
        self._tokenizer = None
        self._verified_mounts = {}

    def check(self):
        observed = self.source.read("KAGGLE_UPLOAD_MANIFEST.json")
        if digest(observed) != self.pins["upload_manifest_sha256"]:
            raise ValueError("Select the expanded 6.29 GB LifeLM private model release")
        self.read("HISTORICAL_EVALUATION_PLAN.json")
        rows = {}
        for name, pin in self.files.items():
            if name.startswith("assets/"):
                actual = self.source.sha(name)
                if actual != pin["sha256"]:
                    raise ValueError(f"Model input SHA-256 differs: {name}")
                rows[name] = actual
        if len(self.models) != 17 or len(rows) != 18:
            raise ValueError("Expected 17 authenticated checkpoints and frozen tokenizer")
        return rows

    def read(self, name):
        raw = self.source.read(name)
        pin = self.files[name]
        if len(raw) != pin["bytes"] or digest(raw) != pin["sha256"]:
            raise ValueError(f"Model package member differs: {name}")
        return raw

    def load(self, key, device):
        import torch
        from tokenizers import Tokenizer
        from campaign.assets import MODEL_CONFIG, WEIGHTS, tensor_digest
        from lifelm_v02_week_3.transformer import LifeLMGPT

        info = self.models[key]
        historical = info["route"] == "expanded_kaggle"
        name = f"assets/{'history/' if historical else ''}{key}.pt"
        if self.source.zip:
            saved = torch.load(io.BytesIO(self.read(name)), weights_only=True, map_location="cpu")
        else:
            path = self.source.disk_path(name)
            cursor = path.stat()
            identity = (cursor.st_dev,cursor.st_ino,cursor.st_size,cursor.st_mtime_ns,cursor.st_ctime_ns)
            if self._verified_mounts.get(name) != identity:
                if self.source.sha(name) != self.files[name]["sha256"]:
                    raise ValueError(f"Mounted model changed: {name}")
                self._verified_mounts[name] = identity
            saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if historical and set(saved) != {"model", "model_config"}:
            raise ValueError(f"Historical export schema differs: {key}")
        config, state = saved["model_config"], saved["model"]
        if any(config[k] != v for k, v in MODEL_CONFIG.items() if k != "context_length") or (
                config["context_length"] != info["context_capacity"]):
            raise ValueError(f"Model architecture differs: {key}")
        if (historical or key in WEIGHTS) and tensor_digest(state) != info["tensor_sha256"]:
            raise ValueError(f"Model tensor identity differs: {key}")
        model = LifeLMGPT(config)
        model.load_state_dict(state, strict=True)
        model.requires_grad_(False).eval().to(device)
        if self._tokenizer is None:
            self._tokenizer = Tokenizer.from_str(self.read("assets/tokenizer.json").decode())
        if self._tokenizer.get_vocab_size() != config["vocab_size"] or self._tokenizer.token_to_id("<|endoftext|>") != 0:
            raise ValueError("Tokenizer configuration mismatch")
        return model, self._tokenizer
