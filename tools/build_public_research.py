"""Project published Zenodo aggregates into the existing research dashboard format."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/data"
ARCHIVE_SHA256 = (ROOT / "research/archive-sha256.txt").read_text().strip()

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def panel(number, family, label, value, count, row_label, *, ci=None, limitation, **columns):
    path, = DATA.glob(f"S{number}_*.csv")
    with path.open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    rows = []
    for sample in raw:
        row = {"label": row_label(sample), "value": float(sample[value]), "n": int(sample[count]),
               "lo": None, "hi": None}
        if ci:
            row.update(lo=float(sample[ci[0]]), hi=float(sample[ci[1]]))
        for key, field in columns.items():
            if sample[field]:
                row[key] = int(sample[field]) if key in ("layer", "head") else sample[field]
        rows.append(row)
    return {"family": family, "campaign": "supplementary", "label": label, "metric": value,
            "unit": raw[0].get("unit", "") or {1: "%", 2: "bits per byte", 5: "nats per target token"}[number],
            "kind": "rows", "rows": rows, "source": {"file": f"research/data/{path.name}",
            "sha256": digest(path), "archive_sha256": ARCHIVE_SHA256},
            "limitations": [limitation], "status": "published_aggregate"}

panels = [
    panel(1, "benchmarks", "Matched benchmark accuracy", "accuracy_pct", "n",
          lambda r: f"{r['benchmark']} / {r['checkpoint']}", series="benchmark",
          limitation="Multiple-choice likelihood scores measure candidate ranking."),
    panel(2, "benchmarks", "WikiText byte-weighted bits per byte", "byte_weighted_bpb", "documents",
          lambda r: r["checkpoint"], limitation="The comparison uses 62 matched documents per checkpoint."),
    panel(3, "heads", "Attention-head interventions", "mean", "n",
          lambda r: f"{r['operation']} / layer {r['layer']} / head {r['head']}",
          ci=("ci_lo", "ci_hi"), layer="layer", head="head", series="operation",
          limitation="Effects are measured on the selected checkpoint and prompt set."),
    panel(5, "context", "Context-dependent candidate likelihood margins", "margin_mean", "cases_in_cell",
          lambda r: f"{r['family']} / {r['fixture']} / {r['length']} / {r['position']}",
          ci=("ci_lo", "ci_hi"), series="fixture",
          limitation="These are teacher-forced candidate margins. The saved decoding subset had 0 strict successes in 864 cases."),
]
assert [len(p["rows"]) for p in panels] == [187, 17, 640, 288]
for p in panels:
    assert all(r["n"] > 0 and (r["lo"] is None or r["lo"] <= r["hi"]) for r in p["rows"])
payload = {"format": "lifelm-research-review/1", "approved": False, "panels": panels, "coverage": [],
           "verification": {"spot_checks": sum(len(p["rows"]) for p in panels), "raw_recomputed": False}}
(ROOT/"release/research-dashboard.json").write_text(json.dumps(payload, allow_nan=False, separators=(",", ":"))+"\n")
