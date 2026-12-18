"""Compare production retention against the frozen CPU FP32 protocol."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from fcl03.checkpointing import file_sha256, starting_weights
from fcl03.config import load_config
from fcl03.evaluation import retention_ce, retention_drift
from fcl03.historical import formal_pass
from fcl03.modeling import build_model

SFT64_SHA256 = "c43b0c8590a976f2f18be0f4006397765c9b2cf569f91c6464ad27f3345256a3"
DOMAINS = ("math", "ml", "english")


@torch.inference_mode()
def archived_window_means(model, inputs):
    """Independent comparison using the archived CPU FP32 batch-4 reduction."""
    result = []
    for batch in torch.tensor(inputs, dtype=torch.long).split(4):
        logits = model(batch[:, :-1])
        ce = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1), reduction="none")
        result.extend(ce.reshape(-1, 512).mean(dim=1).tolist())
    return result


def load_panel(name, manifest):
    folder = ROOT / "evaluation/retention"
    domains = {}
    for domain in DOMAINS:
        spec = manifest["panels"][name][domain]
        path = folder / spec["file"]
        if file_sha256(path) != spec["sha256"]:
            raise ValueError(f"Unverified historical retention binary: {path.name}")
        inputs = np.fromfile(path, dtype="<u2").reshape(32, 513)
        for tokens, item in zip(inputs, spec["windows"], strict=True):
            if hashlib.sha256(tokens.tobytes()).hexdigest() != item["input_sha256"]:
                raise ValueError(f"Historical window changed: {item['id']}")
        domains[domain] = inputs
    return domains


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft64", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    config = load_config(ROOT / "configs/fcl03_config.json")
    manifest = json.loads((ROOT / "evaluation/retention/manifest.json").read_text())
    assert manifest["threshold"] == 0.05 and manifest["targets_per_window"] == 512
    data = {name: load_panel(name, manifest) for name in ("primary", "confirmation")}
    outputs = {}
    for label, path, digest in (
            ("base", ROOT / "base.pt", config.base_sha256), ("sft64", args.sft64, SFT64_SHA256)):
        start = time.monotonic()
        state = starting_weights(path, digest, config.model_config)
        model = build_model(config.model_config, state).eval()
        model_reports = {}
        for panel, inputs in data.items():
            model_reports[panel] = retention_ce(model, inputs, torch.device("cpu"))
            for domain, rows in inputs.items():
                old_means = archived_window_means(model, rows)
                report = model_reports[panel][domain]
                historical = manifest["panels"][panel][domain]["windows"]
                prod_delta = max(abs(a - b) for a, b in zip(old_means, report["window_ce"]))
                base_delta = max(abs(nll - row["base_mean_nll"]) for nll, row in zip(old_means, historical))
                assert all(map(math.isfinite, old_means)) and prod_delta < 1e-5
                assert abs(mean(old_means) - report["ce"]) < 1e-5
                if label == "base":
                    assert base_delta < 1e-5
                report["archived_formula_max_difference"] = prod_delta
                report["difference_from_archived_base_max"] = base_delta
                print(panel, label, domain, report["ce"], "parity", prod_delta,
                      "archived Base window max diff", base_delta, flush=True)
        outputs[label] = {"sha256": digest, "panels": model_reports,
                          "seconds": time.monotonic() - start}
        del model, state
    drift = {name: retention_drift(outputs["sft64"]["panels"][name], outputs["base"]["panels"][name])
             for name in data}
    recorded = {
        "method": "CPU FP32, archived four-window batches, exactly 512 next-token targets per window",
        "archive_match_tolerance": 1e-5, "sft64_drift": drift,
        "sft64_clears_both_frozen_panels": formal_pass(drift), "models": outputs,
    }
    args.out.write_text(json.dumps(recorded, indent=2) + "\n")
    print(json.dumps({"sft64_drift": drift, "sft64_clears_both_frozen_panels": formal_pass(drift)}))


if __name__ == "__main__":
    main()
