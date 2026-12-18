"""Reused deterministic tools, evaluated against independent synthetic references."""
from dataclasses import replace
from fractions import Fraction
import hashlib
from pathlib import Path
import tempfile
import json
import math
import time

from lifelm_v02_week_3.inference.calculator import calculate
from lifelm_v02_week_3.inference.lookup import DocumentIndex, LookupConfig, lookup
from lifelm_v02_week_3.inference.math_tools import mathematical_tool
from lifelm_v02_week_3.inference.routing import route_input

from .metrics import objective


def calculator(count):
    for i in range(1, count + 1):
        problems = [(f"{i}*17-4", str(i * 17 - 4)), (f"{i}/7 + 2/9", str(Fraction(i, 7) + Fraction(2, 9))),
                    (f"{i}.25 + 0.50", f"{i}.75"), (f"2^(-{i % 8 + 1})", str(Fraction(1, 2 ** (i % 8 + 1))))]
        for text, expected in problems:
            start = time.perf_counter()
            result = calculate(text).to_dict()
            actual = result.get("value")
            yield {"provenance": "calculator", "input": text, "expected": expected, "actual": result,
                   "correct": objective(str(actual), expected, "numeric"), "seconds": time.perf_counter() - start}
    for text in ("1/0", "sqrt(-1)", "9^9999999999", "2+"):
        start = time.perf_counter()
        result = calculate(text)
        yield {"provenance": "calculator", "input": text, "expected": "bounded error", "actual": result.to_dict(),
               "correct": result.is_error(), "seconds": time.perf_counter() - start}


def math_and_router():
    cases = (
        ({"op": "dot", "a": [2, 3], "b": [4, -1]}, "5"),
        ({"op": "determinant", "a": [[1, 2], [3, 4]]}, "-2"),
        ({"op": "convert", "value": 1, "from": "km", "to": "m"}, "1000"),
        ({"op": "evaluate_polynomial", "polynomial": "x^2+1", "x": 3}, "10"),
        ({"op": "unknown"}, None),
    )
    for request, expected in cases:
        start = time.perf_counter()
        response = mathematical_tool(json.dumps(request))
        yield {"provenance": "mathematical_tool", "input": request, "expected": expected, "actual": response,
               "correct": not response["success"] if expected is None else response.get("success") and str(response["value"].get("value") if isinstance(response["value"], dict) else response["value"]) == expected,
               "seconds": time.perf_counter() - start}
    for expected, inputs in (("calculator", ("/calc 2+2", "2+2", "What is 50% of 18?")),
                             ("native", ("Explain gradients", "What is a tensor?")),
                             ("lookup", ("/lookup archive capacity",)),
                             ("error", ("/unknown", ""))):
        for text in inputs:
            start = time.perf_counter()
            response = route_input(text).to_dict()
            yield {"provenance": "router", "input": text, "expected": expected, "actual": response,
                   "correct": response.get("route") == expected, "seconds": time.perf_counter() - start}


def retrieval(count, config):
    config = replace(LookupConfig(), **config)
    start = time.perf_counter()
    docs = {}
    for i in range(count):
        name = f"synthetic-{i:04d}.txt"
        entity = f"Radial unit R{i:04d}"
        docs[name] = f"The count for {entity} is {100 + i} units. Its enclosure is gray."
    with tempfile.TemporaryDirectory(prefix="lifelm-retrieval-") as tmp:
        folder = Path(tmp)
        approved = {}
        for name, text in docs.items():
            (folder / name).write_text(text)
            approved[name] = {"sha256": hashlib.sha256(text.encode()).hexdigest(),
                              "id": name, "title": name, "topic": "synthetic"}
        index = DocumentIndex(config, folder, approved)
        paths = list(docs)
        for i in range(0, len(paths), 16):
            index.add_documents([Path(name) for name in paths[i:i + 16]])
    build = time.perf_counter() - start
    for i, (name, text) in enumerate(docs.items()):
        entity = f"Radial unit R{i:04d}"
        for q, expected in ((f"What is the count of {entity}?", name),
                            (f"What is the mass of {entity}?", None),
                            (f"What is the count of Radial unit U{i:04d}?", None),
                            (f"What is the temperature of {entity}?", None)):
            start = time.perf_counter()
            result = lookup(q, config, index)
            receipt = result.to_dict()
            paths = [hit.source_path for hit in result.excerpts]
            rank = paths.index(expected) + 1 if expected in paths else None
            supported = receipt["status"] == "supported"
            yield {"provenance": "retrieval", "query": q, "expected_source": expected,
                   "answerable": expected is not None, "actual": receipt, "supported": supported,
                   "false_support": expected is None and supported, "correct": (supported and rank is not None) if expected else not supported,
                   "recall_at_k": int(rank is not None) if expected else None,
                   "precision_at_k": (1 / len(paths) if rank else 0) if expected and paths else None,
                   "reciprocal_rank": (1 / rank if rank else 0) if expected else None,
                   "ndcg": (1 / math.log2(rank + 1) if rank else 0) if expected else None,
                   "fidelity": all(hit.text in docs.get(hit.source_path, "") for hit in result.excerpts),
                   "index_build_seconds": build, "seconds": time.perf_counter() - start}
