"""Prepare blinded requests and score the original frozen rubric from recorded judgments."""

import argparse
import json
from pathlib import Path
import random

from evaluate_checkpoint import data, evaluation
from grade_frozen import format_ok
from research.lifelm_generation_phase_a.pilot import save_json


NAMES = ("signed-and-quantity", "context-8k-lora")


def prepare(folder, names):
    reports = {name: load(folder / f"{name}_development.json") for name in names}
    entries = {name: {row["id"]: row for row in report["entries"]} for name, report in reports.items()}
    rng = random.Random(533088)
    assignments, blind = {}, []
    for key, baseline in entries[names[0]].items():
        assignments[key] = list(names)
        rng.shuffle(assignments[key])
        blind.append(dict(id=key, category=baseline["category"],
                          question=baseline["question"], reference=baseline["reference"],
                          rubric=baseline["rubric"], evidence=baseline["evidence_sources"],
                          baseline=baseline["base"],
                          responses=[entries[name][key]["candidate"]["answer"] for name in assignments[key]]))
    save_json(folder / "blind-assignments.json", assignments)
    save_json(folder / "blind-review-input.json", blind)


def load(path):
    return json.loads(path.read_text())


def score(folder, annotation_path):
    annotations = load(annotation_path)
    judgments = annotations["grades"]
    assignments = load(folder / "blind-assignments.json")
    frozen = data.preparation()
    grades = {name: [] for name in NAMES}
    regulations = {name: {} for name in NAMES}
    reports = {name: load(folder / f"{name}_development.json") for name in NAMES}
    index = {name: {row["id"]: row for row in report["entries"]} for name, report in reports.items()}
    assert set(judgments) == set(assignments)
    for key, names in assignments.items():
        assert len(judgments[key]) == len(names)
        for name, (grade, note) in zip(names, judgments[key], strict=True):
            row = index[name][key]
            record = dict(id=key, grade=grade, note=note)
            if row["rubric"]["format_rule"]:
                record.update(base_format=format_ok(row, row["base"]["answer"]),
                              candidate_format=format_ok(row, row["candidate"]["answer"]))
            grades[name].append(record)
            if row["category"] in evaluation.REGRESSION_DOMAINS:
                regressed = row["base"]["grade"] == 2 and grade < 2
                regulations[name][row["category"]] = (
                    regulations[name].get(row["category"], False) or regressed)
    for name in NAMES:
        review = dict(checkpoint_sha256=reports[name]["checkpoint_sha256"],
                      reviewer=annotations["reviewer"], clear_regression=regulations[name], rows=grades[name])
        retention = load(folder / f"{name}_retention_primary.json")
        result = evaluation.score_gate(frozen, reports[name], retention, review)
        save_json(folder / f"{name}_rubric_review.json", review)
        save_json(folder / f"{name}_gate.json", result)
        print(name, result["candidate_usable"], result["retention_delta"], result["decision"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--annotations", type=Path)
    args = parser.parse_args()
    if args.annotations:
        score(args.folder, args.annotations)
    else:
        prepare(args.folder, NAMES)


if __name__ == "__main__":
    main()
