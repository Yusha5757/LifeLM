"""Targeted application, cache, quantization, retrieval and scoring probes."""
from pathlib import Path
import argparse
import gc
import json

import torch

from lifelm_v02_week_3.inference import app as backend
from lifelm_v02_week_3.inference.candidates import score_continuations
from lifelm_v02_week_3.inference.config import get_preset
from lifelm_v02_week_3.inference.cpu_runtime import measure_text_generation
from lifelm_v02_week_3.inference.lookup import DocumentIndex, LookupConfig, load_synthetic_fixture, lookup
from lifelm_v02_week_3.inference.quantization import quantize_model_dynamic
from verify_generation import ENGINE_BASE, metrics


HERE = Path(__file__).resolve().parent


def measure(model, tokenizer, prompt, ids, budget, optimized=True, cached=True, precision="fp32"):
    options = ENGINE_BASE | {"use_optimized": optimized, "kv_cache_enabled": cached, "max_new_tokens": budget}
    output, generated, reason, timing = measure_text_generation(
        model=model, tokenizer=tokenizer, prompt_ids=ids, vocab_size=tokenizer.get_vocab_size(), **options)
    return dict(prompt=prompt, prompt_ids=ids, prompt_tokens=len(ids), generated_ids=generated, text=output,
                stop_reason=reason, timing=timing, settings=options, precision=precision,
                metrics=metrics(generated, output, reason))


def verify_tools():
    app = backend.create_app()
    synthetic = DocumentIndex(LookupConfig())
    synthetic.chunks = load_synthetic_fixture()
    synthetic.document_texts = [item["text"] for item in synthetic.chunks]
    synthetic.source_paths = [item["source"] for item in synthetic.chunks]
    retrieval = []
    for index, question, expected, source in (
        (synthetic, "What is the room fee for Fenlow and Ospen?", "related", "room_assignment.md"),
        (synthetic, "What is the registration fee for the conference?", "supported", "fee_info.md"),
        (synthetic, "What is the registration fee for the workshop?", "related", None),
        (app.lookup_index, "Explain gradient descent", "related", "optimization.md"),
        (app.lookup_index, "What is variance?", "related", "arithmetic.md"),
        (app.lookup_index, "What is the value for precision in this example?", "supported", "evaluation.md"),
        (app.lookup_index, "Zzyzx Observatory", "no_sources", None),
    ):
        outcome = lookup(question, index=index)
        fidelity = True
        for excerpt in outcome.excerpts:
            if index is app.lookup_index:
                source_text = (backend.KNOWLEDGE / excerpt.source_path).read_text()
                fidelity &= excerpt.text == source_text[excerpt.start_char:excerpt.end_char]
        assert outcome.status.value == expected, (question, outcome.status)
        assert fidelity, question
        retrieval.append({"question": question, "expected_status": expected, "expected_source": source,
                          "source_recalled": source in [e.source_path for e in outcome.excerpts] if source else None,
                          "fidelity": fidelity if index is app.lookup_index else None, "result": outcome.to_dict()})
    hybrid = backend.create_app(get_preset("retrieval_assisted", lookup_title_weight=1))
    comparisons = []
    for question in ("SGD", "training variance", "gradient descent"):
        direct_hits = app.lookup_index.search(question)
        hybrid_hits = hybrid.lookup_index.search(question)
        comparisons.append({"query": question, "bm25": direct_hits, "hybrid": hybrid_hits})
    tools = {query: app.process_input(query) for query in (
        "/calc 2^-3", "What is 15 percent of 600?", "Now divide that by 5",
        '/math {"op":"solve","equation":"x²-5x+6=0"}', '/math {"op":"convert","value":32,"from":"F","to":"C"}',
    )}
    assert all(response["success"] for response in tools.values())
    return {"retrieval": retrieval, "hybrid_comparison": comparisons, "tools": tools}


def main():
    selected = "repetition_resistant"
    app = backend.create_app(get_preset(selected, conversation_enabled=False, collect_token_ids=True))
    panel = json.loads((HERE / "generation_confirm.json").read_text())["runs"]
    integrated = []
    for name in ("gradient", "precision", "overfit"):
        reference = next(row for row in panel if row["preset"] == "trigram" and row["id"] == name)
        result = app.process_input(reference["question"])
        assert result["success"] and result["generated_ids"] == reference["generated_ids"], result
        assert result["record"]["prompt_ids"] == reference["prompt_ids"]
        integrated.append({"id": name, "prompt": reference["question"], "parity": True, "result": result})
    replay = app.replay(integrated[0]["result"]["record"], integrated[0]["result"]["settings"])
    assert replay["token_parity"]

    performance = {}
    quantized = {}
    with app._local_model() as (model, tokenizer, _, _, _):
        short = "User: What is gradient descent?\nAssistant:"
        short_ids = tokenizer.encode(short, add_special_tokens=False).ids
        background = ("The evaluation compared prediction errors across two forecasting systems. "
                      "The group kept the test data separate from model selection. ")
        long_ids = tokenizer.encode(background * 90, add_special_tokens=False).ids[:1024]
        long = tokenizer.decode(long_ids)
        for name, prompt, ids, budget in (("short", short, short_ids, 32), ("long", long, long_ids, 8)):
            cached = measure(model, tokenizer, prompt, ids, budget)
            uncached = measure(model, tokenizer, prompt, ids, budget, optimized=False, cached=False)
            performance[name] = {"cached": cached, "uncached": uncached,
                                 "output_parity": (cached["generated_ids"], cached["stop_reason"]) ==
                                                  (uncached["generated_ids"], uncached["stop_reason"]),
                                 "speedup": uncached["timing"]["total_seconds"] / cached["timing"]["total_seconds"]}
        questions = [
            ("Gradient descent most directly updates parameters using the", [" negative gradient.", " test set labels.", " output vocabulary."], 0),
            ("In supervised classification, target labels are used to", [" encrypt all features.", " train a predictor.", " eliminate the need for validation."], 1),
            ("A model that performs well on training data but poorly on test data may be", [" underflowing.", " overfitting.", " lossless."], 1),
        ]
        likelihood = [{"expected_index": i, "prompt": question,
                       **score_continuations(model, tokenizer, question, options)} for question, options, i in questions]
        candidate_app = backend.create_app({"temperature": 0.72, "top_p": 0.90, "candidate_count": 2,
                                            "max_new_tokens": 32, "conversation_enabled": False})
    candidate = candidate_app.process_input("Why is a validation set used?")
    assert candidate["success"] and len(candidate["selection"]["attempts"]) == 2
    with app._local_model() as (model, tokenizer, _, _, _):
        quant = quantize_model_dynamic(model, quantize_lm_head=True)
        for name, prompt, ids in (("short", short, short_ids), ("long", long, long_ids)):
            fp32 = performance[name]["cached"]
            outcome = measure(quant, tokenizer, prompt, ids, fp32["settings"]["max_new_tokens"], precision="int8_dynamic")
            quantized[name] = {"fp32": fp32, "int8": outcome,
                               "matching_tokens": fp32["generated_ids"] == outcome["generated_ids"]}
        del quant
    del model
    gc.collect()
    app.update_config({"precision": "int8_dynamic", "max_new_tokens": 8})
    int8_application = app.process_input("Describe the learning rate.")
    assert int8_application["success"] and int8_application["record"]["precision"] == "int8_dynamic"
    assert backend.ASSET_CACHE[1][0].lm_head.weight().dtype == torch.qint8
    app.update_config({"precision": "fp32", "checkpoint": "fcl03_s075", "max_new_tokens": 2})
    switched = app.process_input("Hello.")
    assert switched["record"]["model"]["model_id"] == "fcl03_s075"

    result = {"integrated": integrated, "replay": replay, "performance": performance, "quantization": quantized,
              "int8_application": int8_application, "fallback_application": switched, "candidate_likelihood": likelihood,
               "candidate_generation": candidate, **verify_tools(),
              "rss_scope": "Process-lifetime peak RSS at measurement time. INT8 was evaluated with FP32 resident."}
    (HERE / "runtime_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tools-only", action="store_true")
    args = parser.parse_args()
    if args.tools_only:
        path = HERE / "runtime_results.json"
        current = json.loads(path.read_text()) | verify_tools()
        path.write_text(json.dumps(current, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    else:
        main()
