"""Native generation, counterfactual scoring, and the archived Phase 9.5 gate."""

import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import struct

import torch
from torch.nn import functional as F

from lifelm_v02_week_3.inference.candidates import extract_integer_answer
from lifelm_v02_week_3.inference.engine import generate_text
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, verify_sha256
from lifelm_v02_week_3.inference.prompting import format_prompt


PREPARATION = Path("artifacts_v02/phase95_step1_preparation_20261206_203831")
PREPARATION_SHA256 = "dc2225a042e885bcef691ba7780d5355a26cc347fd5d21ba0f6247423ece2760"
DOMAINS = ("math", "ml", "english")
PANELS = ("primary", "confirmation")
PROTECTED = ("math", "ml", "rag")
EOS = 0
CONTEXT = 2048


def _json_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_frozen_payload(root, out):
    """Create a portable, data-only payload from the authenticated development files."""
    root, out = Path(root), Path(out)
    preparation = root / PREPARATION
    manifest_path = preparation / "manifest.json"
    verify_sha256(manifest_path, PREPARATION_SHA256)
    manifest = json.loads(manifest_path.read_text())
    development = manifest["panels"]["development"]
    policy = manifest["panels"]["retention"]
    names = (development["path"], policy["path"])
    inputs = {name: verify_sha256(preparation / name, manifest["artifact_sha256"][name]) for name in names}
    references = root / development["reference_and_rubric"]
    inputs[development["reference_and_rubric"]] = verify_sha256(references, manifest["data_freeze"]["sha256"])
    references_by_id = {row["id"]: row for row in _json_rows(references)}
    cases = []
    for baseline in _json_rows(preparation / development["path"]):
        reference = references_by_id[baseline["id"]]
        case = {key: reference[key] for key in ("id", "category", "family_id", "question", "rubric")}
        case.update(
            reference=reference["reference_answer"], prompt_ids=baseline["prompt_ids"],
            evidence_sources=baseline["used"], counterfactual=reference.get("counterfactual"),
            answerability=reference.get("answerability"),
            expected_integer=int(reference["exact_answer"]["value"]) if reference.get("candidate_compatible") else None,
            base={"answer": baseline["response"], "stop": baseline["stop"], "generated_ids": baseline["generated_ids"],
                  "grade": baseline["base_grade"], "note": baseline["base_grade_note"]},
        )
        if (baseline["category"], baseline["family_id"]) != (case["category"], case["family_id"]):
            raise ValueError(f"Archived case and rubric disagree for {case['id']}")
        cases.append(case)
    if len(cases) != 64 or len({case["id"] for case in cases}) != 64:
        raise ValueError("Expected exactly 64 unique archived development cases")

    retention_spec = json.loads((preparation / policy["path"]).read_text())
    size = retention_spec["sequence_length"]
    count = retention_spec["count_per_domain_per_panel"]
    if (retention_spec["checkpoint_sha256"] != CHECKPOINT_SHA256
            or retention_spec["stream_format"] != "little-endian uint16"
            or retention_spec["raw_tokens_per_window"] != 513 or size != 512 or count != 32):
        raise ValueError("Unexpected original retention policy")

    streams = {panel: {} for panel in PANELS}
    for domain in DOMAINS:
        source = retention_spec["domains"][domain]
        path = root / source["path"]
        if path.name != "validation.bin":
            raise ValueError("Original retention policy must use only pretraining validation streams")
        inputs[source["path"]] = verify_sha256(path, source["sha256"])
        with path.open("rb") as file:
            for panel in PANELS:
                selected = [row for row in source["windows"] if row["panel"] == panel]
                if len(selected) != count or len({row["id"] for row in selected}) != count:
                    raise ValueError(f"Wrong retention sample count for {domain}/{panel}")
                windows = []
                for row in selected:
                    file.seek(row["offset_0"] * 2)
                    raw = file.read((size + 1) * 2)
                    if len(raw) != (size + 1) * 2 or sha256(raw).hexdigest() != row["input_sha256"]:
                        raise ValueError(f"Original retention window hash mismatch for {row['id']}")
                    windows.append(dict(row, tokens=struct.unpack(f"<{size + 1}H", raw)))
                streams[panel][domain] = windows

    payload = {
        "schema": "lifelm-s3-archived-development-and-retention-v1",
        "source_manifest_sha256": PREPARATION_SHA256,
        "sources": inputs,
        "expected_base_sha256": CHECKPOINT_SHA256,
        "development": {"settings": development["settings"], "cases": cases},
        "checkpoint_gate": manifest["checkpoint_gate"],
        "retention": {
            "targets_per_window": size, "count_per_domain_per_panel": count,
            "batch_size": retention_spec["compute"]["batch_size"],
            "threshold": policy["threshold_nats_per_token"], "panels": streams,
        },
    }
    with out.open("x") as file:
        json.dump(payload, file, separators=(",", ":"), allow_nan=False)
        file.write("\n")
    return payload


@contextmanager
def _fp32(model, device):
    device = torch.device(device)
    parameter = next(model.parameters())
    if parameter.device.type != device.type or (
            device.index is not None and parameter.device.index != device.index):
        raise ValueError("Evaluation device differs from model device")
    if parameter.dtype != torch.float32:
        raise ValueError("Native evaluation requires FP32 parameters")
    restore_training = model.training
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    model.eval()
    try:
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        model.train(restore_training)


def _generate(model, tokenizer, prompt_ids, device, new_tokens, settings=None):
    settings = settings or {}
    return generate_text(
        model, prompt_ids, tokenizer, device=device, context_length=CONTEXT,
        max_new_tokens=new_tokens, eos_id=EOS, use_optimized=True, temperature=0,
        top_p=1, seed=settings.get("seed", 42), role_stopping=False,
        initial_eos_suppression=False, short_cycle_detection=False, stop_sequences=(),
    )


def _normalize(text):
    return " ".join(text.strip().casefold().split())


def _exact(response, answer):
    got, expected = _normalize(response), _normalize(answer)
    return got == expected or (expected[-1:] not in ".!?" and got in (
        expected + ".", expected + "!", expected + "?",
    ))


def evaluate_groups(model, tokenizer, groups, device, deadline):
    """Generate every cell and require exact content in every answerable cell per group."""
    rows, complete, primary_complete = [], 0, 0
    answers = []
    with _fp32(model, device):
        for group_index, group in enumerate(groups):
            outcomes, primary = [], []
            for source in group:
                deadline()
                prompt, answer = source["prompt"], source["answer"]
                if not answer.strip():
                    raise ValueError("Grouped confirmation has an empty answer")
                ids = tokenizer.encode(format_prompt(prompt, "qa")).ids
                cap = 16
                if not ids or not all(0 < token < tokenizer.get_vocab_size() for token in ids):
                    raise ValueError("Group prompt contains invalid native tokens")
                if len(ids) + cap > CONTEXT:
                    raise ValueError("Held-out prompt would be truncated")
                response, generated, stop = _generate(model, tokenizer, ids, device, cap)
                exact = _exact(response, answer)
                known = _normalize(answer) != "unknown"
                row = dict(source, group=group_index, response=response, generated_ids=generated,
                           exact=exact, stop=stop, answerable=known)
                rows.append(row)
                if known:
                    outcomes.append(exact)
                    answers.append(row)
                    if source.get("kind", "answerable") == "answerable":
                        primary.append(exact)
            if not outcomes:
                raise ValueError(f"Group {group_index} has no answerable cases")
            complete += all(outcomes)
            primary_complete += bool(primary) and all(primary)
    if not answers:
        raise ValueError("Expected nonempty group evaluation")
    missing_rows = [row for row in rows if not row["answerable"]]
    by_kind = {}
    for row in rows:
        kind = row.get("kind", "answerable" if row["answerable"] else "missing")
        totals = by_kind.setdefault(kind, {"items": 0, "exact": 0})
        totals["items"] += 1
        totals["exact"] += row["exact"]
    return {
        "summary": {
            "exact": sum(row["exact"] for row in answers), "answerable": len(answers),
            "complete": complete, "primary_complete": primary_complete, "groups": len(groups),
            "known_false_unknown": sum(_exact(row["response"], "unknown") for row in answers),
            "missing_exact": sum(row["exact"] for row in missing_rows), "missing": len(missing_rows),
            "eos": sum(row["stop"] == "eos" for row in rows),
        },
        "by_kind": by_kind, "rows": rows,
    }


def frozen(model, tokenizer, payload, device, deadline):
    """Generate on the exact archived 64 prompt-ID sequences under native greedy decoding."""
    spec = payload["development"]
    settings = spec["settings"]
    expected = {
        "context_length": CONTEXT, "precision": "fp32", "use_optimized": True,
        "max_new_tokens": 40, "temperature": 0, "top_p": 1, "eos_id": EOS, "seed": 42,
        "role_stopping": False, "initial_eos_suppression": False, "extra_stop_sequences": [],
        "short_cycle_detection": False, "native_exact_repetition_stop": True,
    }
    if any(settings[key] != expected[key] for key in expected):
        raise ValueError("Archived development decoding policy changed")
    entries, template = [], []
    with _fp32(model, device):
        for case in spec["cases"]:
            deadline()
            response, generated, stop = _generate(
                model, tokenizer, case["prompt_ids"], device, settings["max_new_tokens"], settings,
            )
            if case["expected_integer"] is None:
                integer = None
            else:
                integer = {
                    "expected": case["expected_integer"],
                    "base": extract_integer_answer({
                        "text": case["base"]["answer"], "reason": case["base"]["stop"],
                    }),
                    "candidate": extract_integer_answer({"text": response, "reason": stop}),
                }
            match = stop == "eos" and response.strip() == case["reference"].strip()
            entries.append(dict(case, exact_reference_eos=match, integer_answer=integer,
                                candidate={"answer": response, "generated_ids": generated, "stop": stop}))
            review_row = {"id": case["id"], "grade": None, "note": ""}
            if case["rubric"].get("format_rule"):
                review_row.update(base_format=None, candidate_format=None)
            template.append(review_row)
    integer_rows = [row["integer_answer"] for row in entries if row["integer_answer"] is not None]
    return {
        "kind": "development", "panel": "full", "settings": settings, "execution_device": str(device),
        "expected_base_sha256": payload["expected_base_sha256"], "checkpoint_gate": payload["checkpoint_gate"],
        "summary": {
            "judgment": "pending_manual_review",
            "base_usable": sum(entry["base"]["grade"] == 2 for entry in entries),
            "candidate_exact_reference_with_eos": sum(entry["exact_reference_eos"] for entry in entries),
            "reference_exact_matches_only": True,
            "manual_review_ids": [entry["id"] for entry in entries],
            "stops": dict(Counter(entry["candidate"]["stop"] for entry in entries)),
            "integer": {"eligible": len(integer_rows),
                        "base_correct": sum(row["base"] == row["expected"] for row in integer_rows),
                        "candidate_correct": sum(row["candidate"] == row["expected"] for row in integer_rows)},
        },
        "entries": entries,
        "review_template": {"clear_regression": dict.fromkeys(PROTECTED), "rows": template},
    }


def retention(model, payload, device, deadline):
    """Score the original independent primary and confirmation windows in FP32."""
    spec = payload["retention"]
    size = spec["targets_per_window"]
    threshold = spec["threshold"]
    results = {"threshold": threshold, "execution_device": str(device),
               "expected_base_sha256": payload["expected_base_sha256"]}
    with _fp32(model, device):
        for panel in PANELS:
            domains = {}
            for name in DOMAINS:
                windows = spec["panels"][panel][name]
                if len(windows) != spec["count_per_domain_per_panel"]:
                    raise ValueError("Original validation window count changed")
                paired = []
                for offset in range(0, len(windows), spec["batch_size"]):
                    deadline()
                    batch = windows[offset:offset + spec["batch_size"]]
                    token_rows = [row["tokens"] for row in batch]
                    if any(len(tokens) != size + 1 for tokens in token_rows):
                        raise ValueError("Original validation window length changed")
                    for row in batch:
                        raw = struct.pack(f"<{size + 1}H", *row["tokens"])
                        if sha256(raw).hexdigest() != row["input_sha256"]:
                            raise ValueError(f"Original validation window hash mismatch for {row['id']}")
                    tokens = torch.tensor(token_rows, dtype=torch.long, device=device)
                    logits = model(tokens[:, :-1])
                    if logits.dtype != torch.float32:
                        raise ValueError("Expected native FP32 validation logits")
                    losses = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1), reduction="none")
                    means = losses.reshape(len(batch), size).mean(dim=1).tolist()
                    for row, mean in zip(batch, means, strict=True):
                        if not math.isfinite(mean) or not math.isfinite(row["base_mean_nll"]):
                            raise FloatingPointError(f"Nonfinite validation score for {row['id']}")
                        paired.append({"id": row["id"], "offset_0": row["offset_0"],
                                       "base_nll": row["base_mean_nll"], "candidate_nll": mean,
                                       "delta": mean - row["base_mean_nll"]})
                domains[name] = {"mean_delta": statistics.mean(row["delta"] for row in paired),
                                 "windows": paired}
            results[panel] = {"kind": "retention", "panel": panel, "domains": domains,
                              "targets_per_window": size,
                              "passes": all(row["mean_delta"] <= threshold for row in domains.values())}
    results["passes"] = all(results[panel]["passes"] for panel in PANELS)
    return results


def manual_frozen_gate(generation, retention_result, review):
    """Apply original fixed acceptance rules to an explicit, complete owner review."""
    if generation["panel"] != "full" or len(generation["entries"]) != 64:
        raise ValueError("Expected the archived 64-case development panel")
    ids = [row["id"] for row in generation["entries"]]
    grades = {row["id"]: row for row in review["rows"]}
    if len(set(ids)) != 64 or len(review["rows"]) != 64 or set(ids) != grades.keys():
        raise ValueError("Exactly one review required for each case")
    identity = generation.get("checkpoint_sha256")
    if identity is not None and (retention_result.get("checkpoint_sha256") != identity
                                 or review.get("checkpoint_sha256") != identity):
        raise ValueError("Generation, retention and review must identify the same checkpoint")
    regression = review["clear_regression"]
    if set(regression) != set(PROTECTED) or any(type(regression[key]) is not bool for key in PROTECTED):
        raise ValueError("Complete yes/no decisions for the three protected behavior categories")
    base_usable = base_eos = base_format = candidate_usable = candidate_eos = candidate_format = 0
    categories, pairs, grounded = {}, {}, {}
    for row in generation["entries"]:
        baseline, reviewed = row["base"], grades[row["id"]]
        if type(reviewed["grade"]) is not int or reviewed["grade"] not in (0, 1, 2):
            raise ValueError(f"Expected an explicit 0, 1, or 2 review grade for {row['id']}")
        base_ok = baseline["grade"] == 2
        candidate_ok = reviewed["grade"] == 2
        base_usable += base_ok
        candidate_usable += candidate_ok
        base_eos += base_ok and baseline["stop"] == "eos"
        candidate_eos += candidate_ok and row["candidate"]["stop"] == "eos"
        category = categories.setdefault(row["category"], {"base_usable": 0, "candidate_usable": 0})
        category["base_usable"] += base_ok
        category["candidate_usable"] += candidate_ok
        if row.get("answerability"):
            band = grounded.setdefault(row["answerability"], {"base_usable": 0, "candidate_usable": 0})
            band["base_usable"] += base_ok
            band["candidate_usable"] += candidate_ok
        if row.get("counterfactual"):
            pairs.setdefault(row["counterfactual"]["pair_id"], []).append((base_ok, candidate_ok))
        if row["rubric"].get("format_rule"):
            if type(reviewed["base_format"]) is not bool or type(reviewed["candidate_format"]) is not bool:
                raise ValueError(f"Complete both format judgments for {row['id']}")
            base_format += reviewed["base_format"]
            candidate_format += reviewed["candidate_format"]
            category["base_format"] = category.get("base_format", 0) + reviewed["base_format"]
            category["candidate_format"] = category.get("candidate_format", 0) + reviewed["candidate_format"]
    gain = candidate_usable - base_usable
    behavior = (gain >= generation["checkpoint_gate"]["minimum_delta_usable_out_of_64"]
                and (candidate_eos > base_eos or candidate_format > base_format)
                and not any(regression.values()))
    primary = retention_result["primary"]["passes"]
    return {
        "decision": "pass" if behavior and primary else
                    "retention_provisional" if behavior else "behavior_below_gate",
        "checkpoint_sha256": identity,
        "base_usable": base_usable, "candidate_usable": candidate_usable, "usable_gain": gain,
        "base_complete_eos": base_eos, "candidate_complete_eos": candidate_eos,
        "base_format_passes": base_format, "candidate_format_passes": candidate_format,
        "clear_regression": regression, "retention_primary_passes": primary,
        "retention_both_pass": retention_result["passes"],
        "by_category": categories, "grounded_by_answerability": grounded,
        "complete_evidence_pairs": {
            "total": len(pairs),
            "base": sum(len(rows) == 2 and all(pair[0] for pair in rows) for rows in pairs.values()),
            "candidate": sum(len(rows) == 2 and all(pair[1] for pair in rows) for rows in pairs.values()),
        },
        "retention_delta": {domain: data["mean_delta"] for domain, data in retention_result["primary"]["domains"].items()},
        "retention_threshold": retention_result["threshold"],
        "generation_device": generation["execution_device"],
        "retention_device": retention_result["execution_device"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="mode", required=True)
    build = tasks.add_parser("build")
    build.add_argument("root", type=Path)
    build.add_argument("out", type=Path)
    grade = tasks.add_parser("grade")
    grade.add_argument("generation", type=Path)
    grade.add_argument("retention", type=Path)
    grade.add_argument("review", type=Path)
    args = parser.parse_args()
    if args.mode == "build":
        build_frozen_payload(args.root, args.out)
    else:
        result = manual_frozen_gate(*(json.loads(path.read_text()) for path in (
            args.generation, args.retention, args.review,
        )))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
