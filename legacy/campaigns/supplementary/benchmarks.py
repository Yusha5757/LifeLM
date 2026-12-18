"""Matched item banks with revision and byte-pinned public sources."""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import io
import json
import re
from urllib.request import Request, urlopen

from .evidence import digest

ARC = "210d026faf9955653af8916fad021475a3f00453"
SOURCES = {
    "arc_easy": ("allenai/ai2_arc", ARC, "ARC-Easy/test-00000-of-00001.parquet",
                 "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177", "test", "CC BY-SA 4.0", 2376),
    "arc_challenge": ("allenai/ai2_arc", ARC, "ARC-Challenge/test-00000-of-00001.parquet",
                      "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9", "test", "CC BY-SA 4.0", 1172),
    "hellaswag": ("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", "data/validation-00000-of-00001.parquet",
                  "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd", "validation", "MIT (publisher card)", 10042),
    "mmlu": ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", "all/test-00000-of-00001.parquet",
             "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7", "test", "MIT", 14042),
}
OLDER = ("piqa", "boolq", "sciq", "lambada", "blimp", "winogrande", "truthfulqa_mc", "wikitext", "gsm8k")


def clean(text):
    return re.sub(r"\s+", " ", re.sub(r"\s*\[title\]\s*", ". ", str(text))).strip()


def adapt(name, source):
    if name.startswith("arc_"):
        choices = source["choices"]
        if isinstance(choices,dict):
            options, labels = choices["text"], choices["label"]
        else:
            options, labels = [c["text"] for c in choices], [c["label"] for c in choices]
        return {"id": name + "-" + source["id"], "prompt": source["question"] + "\nAnswer:",
                "options": [" " + x for x in options], "answer": labels.index(source["answerKey"])}
    if name == "hellaswag":
        context = f"{source['activity_label']}: {source['ctx_a']} {source['ctx_b'].capitalize()}"
        return {"id": f"hellaswag-{source['ind']}", "prompt": clean(context),
                "options": [" " + clean(x) for x in source["endings"]], "answer": int(source["label"])}
    options = source["choices"]
    subject = source["subject"]
    question = source["question"]
    prompt = f"The following is a multiple choice question about {subject.replace('_', ' ')}.\n{question}\n"
    prompt += "\n".join(f"{letter}. {text}" for letter, text in zip("ABCD", options))
    return {"id": f"mmlu-{subject}-{digest(question.encode())[:24]}", "prompt": question + "\nAnswer:",
            "letter_prompt": prompt + "\nAnswer:", "options": [" " + x for x in options],
            "answer": int(source["answer"]), "subject": subject}


def download(name, internet):
    repo, revision, path, checksum, split, license_name, expected = SOURCES[name]
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
    receipt = {"source": url, "revision": revision, "sha256": checksum, "split": split, "license": license_name,
               "raw_item_limit": expected, "contamination": "unknown"}
    if not internet:
        return [], receipt | {"status": "unavailable", "reason": "Benchmark Internet access disabled"}
    try:
        import pyarrow.parquet as pq
        with urlopen(Request(url, headers={"User-Agent": "LifeLM-supplementary-1.0"}), timeout=18) as stream:
            raw = stream.read(24 * 1024 * 1024 + 1)
        if len(raw) > 24 * 1024 * 1024 or digest(raw) != checksum:
            raise ValueError("Publisher Parquet SHA-256 differs")
        rows = pq.read_table(io.BytesIO(raw)).to_pylist()
        if len(rows) != expected:
            raise ValueError(f"Expected {expected} source examples, received {len(rows)}")
        items = [adapt(name, source) for source in rows]
        unique = {r["id"]: r for r in items}
        if len(unique) != len(items):
            # Duplicate text in MMLU can be disambiguated by its original row ordinal.
            if name != "mmlu":
                raise ValueError("Duplicate benchmark ID")
            items = [r | {"id": f"{r['id']}-{i}"} for i, r in enumerate(items)]
        return items, receipt | {"status": "available", "rows": len(items)}
    except Exception as exc:
        return [], receipt | {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}


def panels(models, internet):
    items, receipts = {}, {}
    for name in OLDER:
        raw = models.read(f"benchmarks/{name}.jsonl")
        items[name] = [json.loads(line) for line in raw.splitlines() if line]
        receipts[name] = json.loads(models.read(f"benchmarks/{name}.json"))
        receipts[name] |= {"status": "available", "rows": len(items[name])}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {n: pool.submit(download, n, internet) for n in SOURCES}
        for n, future in futures.items():
            items[n], receipts[n] = future.result()
    return {name: ordered(name, rows) for name, rows in items.items()}, receipts


def ordered(name, rows):
    buckets = defaultdict(list)
    for row in sorted(rows, key=lambda r: digest(f"lml-supp-v1:{name}:{r['id']}".encode())):
        buckets[row.get("subject") or row.get("paradigm") or "-"].append(row)
    order = [deque(v) for _, v in sorted(buckets.items())]
    return [row for i in range(max(map(len, order), default=0)) for q in order if q for row in (q.popleft(),)]


def previous_benchmarks(prior, banks):
    wanted = {n: {r["id"] for r in rows} for n, rows in banks.items()}
    reused = defaultdict(dict)
    for shard in prior.shards("standard_benchmarks"):
        j = shard["job"]
        name, model = j["benchmark"], j.get("model", "final")
        for row in shard["records"]:
            item = row.get("item_id")
            if item not in wanted.get(name, ()) or row.get("status") in {"unavailable", "unscorable"}:
                continue
            correct = row.get("correct", row.get("score", {}).get("objective_correct"))
            if correct is None and row.get("bpb") is None:
                continue
            sample = {k: row[k] for k in ("bpb", "raw_bytes", "sum_logp", "correct", "predictions",
                                                   "answer_index", "ranking", "confidence") if k in row}
            candidate = sample | {"correct": correct, "item_id": item, "production_job_id": j["id"]}
            previous = reused[(name, model)].get(item)
            comparable = lambda r: (r.get("correct"), r.get("bpb"), r.get("predictions"))
            if previous is not None and comparable(previous) != comparable(candidate):
                # Retain the first committed observation and refuse ambiguous reuse.
                raise ValueError(f"Production benchmark has conflicting matched rows: {name}/{model}/{item}")
            reused[(name, model)][item] = candidate
    return reused
