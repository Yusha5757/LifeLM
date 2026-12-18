"""Greedy direct transfer checks, with separate decision and explanation endpoints."""

from collections import defaultdict

from lifelm_v02_week_3.inference.prompting import format_prompt
from .bridge import grade_generated
from .evaluate import _fp32, _generate


def bridge_eval(model, tokenizer, groups, device, deadline):
    rows, by_kind, complete = [], defaultdict(list), 0
    complete_by_kind = defaultdict(int)
    for index, group in enumerate(groups):
        with _fp32(model, device):
            graded = []
            for row in group:
                deadline()
                ids = tokenizer.encode(format_prompt(row["prompt"], "qa")).ids
                text, tokens, stop = _generate(model, tokenizer, ids, device, 36)
                grades = grade_generated(text, stop, row)
                entry = {key: row[key] for key in ("prompt", "answer", "decision", "competing", "reason",
                                                   "kind", "family", "group_id", "query", "assignment_swap")}
                entry.update(group=index, generated=text, generated_ids=tokens, stop=stop, **grades)
                rows.append(entry)
                by_kind[row["kind"]].append(entry)
                graded.append(grades)
        passed = all(item["usable_proxy"] for item in graded)
        complete += passed
        complete_by_kind[group[0]["kind"]] += passed
    return {"summary": {"groups": len(groups), "complete": complete, "items": len(rows),
                        "decision": sum(row["decision"] for row in rows),
                        "usable_proxy": sum(row["usable_proxy"] for row in rows),
                        "by_kind": {name: {"items": len(items),
                                           "complete": complete_by_kind[name],
                                           "decision": sum(item["decision"] for item in items),
                                           "usable_proxy": sum(item["usable_proxy"] for item in items)}
                                    for name, items in by_kind.items()}},
            "rows": rows}


def new_complete_groups(candidate, base):
    """List newly complete groups for a bounded substantive human check."""
    def grouped(report):
        result = defaultdict(list)
        for row in report["rows"]:
            result[row["group_id"]].append(row)
        return result

    previous = grouped(base)
    return {
        name: rows
        for name, rows in grouped(candidate).items()
        if rows and all(item["usable_proxy"] for item in rows)
        and not all(item["usable_proxy"] for item in previous[name])
    }


def accepted_bridge_review(candidate, base, review, checkpoint, minimum):
    if review.get("checkpoint_sha256") != checkpoint:
        raise ValueError("The bridge grading belongs to a different checkpoint")
    groups = new_complete_groups(candidate, base)
    grades = review.get("groups", {})
    if set(grades) != set(groups) or any(type(value) is not bool for value in grades.values()):
        raise ValueError("Enter true or false for each newly complete group")
    return sum(grades.values()) >= minimum
