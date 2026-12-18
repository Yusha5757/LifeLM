"""Verify, review and generate from downloaded Session 3 artifacts on CPU."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from lifelm_posttrain_v1.checkpoint import MODEL_CONFIG, starting_weights
from lifelm_v02_week_3.inference.load_model import TOKENIZER_SHA256, verify_sha256
from lifelm_v02_week_3.inference.prompting import format_prompt
from lifelm_v02_week_3.transformer import LifeLMGPT
from .assets import read_json
from .evaluate import _generate, frozen, manual_frozen_gate, retention


def verified_model(path, sha):
    model = LifeLMGPT(MODEL_CONFIG)
    model.load_state_dict(starting_weights(path, sha, allow_candidate=True), strict=True)
    return model.eval()


def get_selected(folder, owner_review, cpu):
    report = read_json(folder / "session_report.json")
    if report.get("select_after_manual_frozen_gate") and owner_review and cpu:
        s3, raw = report["challenger"], read_json(cpu / "frozen.json")
        ret = read_json(cpu / "retention.json")
        if raw.get("checkpoint_sha256") != s3["sha256"] or ret.get("checkpoint_sha256") != s3["sha256"]:
            raise ValueError("CPU re-evaluation does not match the shortlisted checkpoint")
        if raw.get("execution_device") != "cpu" or ret.get("execution_device") != "cpu":
            raise ValueError("The final original gate requires the CPU FP32 re-evaluation")
        result = manual_frozen_gate(raw, ret, read_json(owner_review))
        if result["decision"] == "pass" and ret["passes"]:
            return folder / s3["path"], s3["sha256"], result
    return folder / "fallback-native.pt", report["fallback_sha256"], None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("audit-cpu", "choose", "generate"):
        p = subs.add_parser(command)
        p.add_argument("folder", type=Path)
        if command in ("choose", "generate"):
            p.add_argument("--review", type=Path)
            p.add_argument("--cpu-review-dir", type=Path)
        if command in ("generate", "audit-cpu"):
            p.add_argument("--tokenizer", type=Path, required=True)
        if command == "audit-cpu":
            p.add_argument("--frozen", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True)
        if command == "generate":
            p.add_argument("--prompt", required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    if args.command != "choose":
        verify_sha256(args.tokenizer, TOKENIZER_SHA256)
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
    device = torch.device("cpu")
    if args.command == "audit-cpu":
        entry = read_json(args.folder / "session_report.json")["challenger"]
        model = verified_model(args.folder / entry["path"], entry["sha256"])
        specification = read_json(args.frozen)
        args.out.mkdir(exist_ok=False, parents=True)
        output = frozen(model, tokenizer, specification, device, lambda: None)
        ret = retention(model, specification, device, lambda: None)
        ret["checkpoint_sha256"] = output["checkpoint_sha256"] = entry["sha256"]
        output["review_template"]["checkpoint_sha256"] = entry["sha256"]
        for name, value in (("frozen.json", output), ("retention.json", ret),
                            ("review.json", output["review_template"])):
            (args.out / name).write_text(json.dumps(value, indent=2) + "\n")
        return
    path, pin, result = get_selected(args.folder, args.review, args.cpu_review_dir)
    verify_sha256(path, pin)
    if args.command == "choose":
        print(json.dumps({"selected": str(path), "sha256": pin, "manual_gate": result}, indent=2))
    else:
        model = verified_model(path, pin)
        ids = tokenizer.encode(format_prompt(args.prompt, "qa")).ids
        if len(ids) + 64 > MODEL_CONFIG["context_length"]:
            raise ValueError("Prompt is too long for the native 2048-token context")
        response, _, stop = _generate(model, tokenizer, ids, device, 64)
        print(response.strip())
        print(f"[stop={stop} checkpoint={path.name}]")


if __name__ == "__main__":
    main()
