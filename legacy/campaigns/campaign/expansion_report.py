"""Observed historical and expansion results, with denominators and provenance."""
from collections import defaultdict
import csv
import html
import io
import statistics

from .store import atomic, write_json


def local_gallery(store):
    export = ladder_export(store, "historical_local")
    write_json(store.root/"historical_ladder.json", export)
    write_ladder_files(store.root, export)
    return export


def ladder_export(store, category):
    models = []
    gallery = []
    for body in store.results(category):
        job, meta = body["job"], body["meta"]
        name = job.get("model") or job.get("checkpoint")
        texts = [r for r in body["records"] if r["kind"] == "text"]
        generations = [r for r in body["records"] if r["kind"] == "generation"]
        for row in generations:
            gallery.append({"model": name, **row})
        tokens = sum(r["scored_units"] for r in texts)
        nll = sum(r["nll_nats"] for r in texts)
        mean = lambda values: statistics.mean(values) if values else None
        models.append({"model":name,"status":body["status"], "reason":meta.get("reason"),
                       "device":meta.get("device","local CPU"),"parameters":meta.get("parameters"),
                       "source_bytes":meta.get("source_bytes"),"context_capacity":meta.get("context_capacity"),
                       "model_load_seconds":meta.get("model_load_seconds"),"process_peak_rss_kib":meta.get("process_peak_rss_kib"),
                       "peak_gpu_allocated_bytes":meta.get("peak_gpu_allocated_bytes"),"scored_units":tokens,
                       "cross_entropy":nll/tokens if tokens else None,
                       "prediction_accuracy":mean([r["prediction_accuracy"] for r in texts if r["scored_units"]]),
                       "mean_document_bpb":mean([r["bpb"] for r in texts if r["bpb"] is not None]),
                       "mean_document_bpc":mean([r["bpc"] for r in texts if r["bpc"] is not None]),
                       "mean_document_perplexity":mean([r["ppl"] for r in texts if r["ppl"] is not None]),
                       "mean_generation_seconds":mean([r["seconds"] for r in generations]),
                       "generation_items":len(generations),"generation_exact":sum(bool(r["score"]["objective_correct"]) for r in generations),
                       "mean_repeat4":mean([r["score"]["repeated_ngrams"]["4"] for r in generations]),
                       "degenerate_generations":sum(bool(r["score"]["degenerate"]) for r in generations),
                       "distinct_outputs":len({r["text"].strip() for r in generations}),
                       "natural_eos":sum(bool(r["score"]["natural_eos"]) for r in generations) if any(
                           r["natural_eos_applicable"] for r in generations) else None,
                       "forward_flops_text":sum(r.get("forward_flops",0) for r in texts),"document_scores":texts})
    base = next((row for row in models if row["model"] == "base"), None)
    if base:
        for row in models:
            if row["scored_units"] == base["scored_units"] and row["cross_entropy"] is not None and base["cross_entropy"] is not None:
                row["cross_entropy_delta_vs_base"] = row["cross_entropy"] - base["cross_entropy"]
                row["accuracy_delta_vs_base"] = row["prediction_accuracy"] - base["prediction_accuracy"]
    return {"rows":models,"gallery":gallery,
            "comparison_rule":"Compare perplexity only within a tokenizer/prediction unit and scoring profile. CPU local probes and fuller GPU panels use distinct denominators."}


def write_ladder_files(root, export):
    rows = export["rows"]
    if rows:
        buffer = io.StringIO()
        fields = list(dict.fromkeys(key for row in rows for key in row if key!="document_scores"))
        csv_writer = csv.DictWriter(buffer,fieldnames=fields,extrasaction="ignore")
        csv_writer.writeheader()
        csv_writer.writerows(rows)
        atomic(root/"historical_ladder.csv",buffer.getvalue().encode())
    gallery = defaultdict(list)
    for row in export["gallery"]:
        gallery[(row["item_id"],row["seed"])].append(row)
    blocks = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>LifeLM historical generations</title>',
              '<style>body{font:16px system-ui;margin:2rem;max-width:1000px;color:#172335}article{display:grid;'
              'grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1rem}section{background:#eef3f9;'
              'overflow-wrap:anywhere;padding:1rem}pre{white-space:pre-wrap}</style><h1>LifeLM historical generations</h1>']
    for rows in gallery.values():
        blocks += ["<h2>"+html.escape(rows[0]["prompt"])+"</h2>","<article>"]
        for row in rows:
            blocks.append("<section><strong>"+html.escape(row["model"])+"</strong><pre>"+html.escape(row["text"])+"</pre></section>")
        blocks.append("</article>")
    blocks.append("</html>")
    atomic(root/"historical_generation_gallery.html","\n".join(blocks).encode())


def augmentation(store, fig):
    root = store.root
    ladder = ladder_export(store,"historical_ladder")
    output = root/"coverage_expansion"
    write_json(output/"HISTORICAL_LADDER.json",ladder)
    write_ladder_files(output,ladder)
    for row in ladder["rows"]:
        if row["mean_document_bpb"] is not None:
            fig["historical_expanded_bpb"].append({"x":row["model"],"y":row["mean_document_bpb"]})
        if row["mean_generation_seconds"] is not None:
            fig["historical_latency"].append({"x":row["model"],"y":row["mean_generation_seconds"]})
    arms = defaultdict(list)
    head_mean = []
    for body in store.results("interpretability"):
        for row in body["records"]:
            if row["intervention"] == "head_mean":
                head_mean.append(row)
                fig["heads_mean"].append({"x":f'{row["layer"]}/{row["head"]}',"y":row["delta_nll"]})
    for body in store.results("assisted"):
        for row in body["records"]:
            arms[row["arm"]].append(row)
    native = {r["item_id"]:int(bool(r.get("score",{}).get("objective_correct"))) for r in arms["native"]}
    grouped = {}
    for name, rows in arms.items():
        if not rows:
            continue
        def avg(key):
            return statistics.mean(int(bool(r.get(key))) for r in rows)
        results = {r["item_id"]:int(bool(r.get("score",{}).get("objective_correct"))) for r in rows}
        count = len(rows)
        matched = results.keys() & native.keys()
        grouped[name] = {"items":count,"exact_accuracy":sum(results.values())/count,
                         "completeness_exact":avg("completeness"),"relevance_proxy":avg("relevance_proxy"),
                         "false_support_on_unanswerable":sum(bool(r["false_support"]) for r in rows if r["fixture"]!="supported"),
                         "unanswerable":sum(r["fixture"]!="supported" for r in rows),"abstention_rate":avg("abstention"),
                         "total_tool_seconds":sum(r["tool_seconds"] for r in rows),
                          "matched_native_items":len(matched),
                         "paired_mean_accuracy_delta":statistics.mean(results[i]-native[i] for i in matched) if matched else None,
                         "mean_generation_seconds":statistics.mean(r.get("generation_seconds",0.) for r in rows),
                         "generated_tokens":sum(r.get("score",{}).get("output_tokens",0) for r in rows)}
        fig["assisted_accuracy"].append({"x":name,"y":grouped[name]["exact_accuracy"]})
    pairs, induction, drift = [], [], []
    for body in store.results("head_interactions"):
        for row in body["records"]:
            pairs.append(row)
            fig["head_interactions"].append({"x":str(row["heads"]),"y":row["interaction_nll"],"group":row["selection"]})
    for body in store.results("induction"):
        key = body["job"].get("model","final")
        for row in body["records"]:
            if row["kind"] == "intervention":
                induction.append(row | {"model":key})
                fig["induction_causal"].append({"x":f'{key}/{row["task"]}/{row["seed"]}',"y":row["patch_nll_restored"],
                                               "group":row["control"]})
    for body in store.results("weight_drift"):
        name = body["job"]["other"]
        split = defaultdict(float)
        for row in body["records"]:
            split[row["component"]] += row["delta_energy"]
            if row.get("spectrum"):
                drift.append({"model":name,**row})
                if row["parameter"]=="token_embedding.weight":
                    for i, val in enumerate(row["spectrum"]["leading_singular_values"]):
                        fig["weight_spectrum"].append({"x":i+1,"y":val,"group":name})
        total=sum(split.values())
        for component, value in split.items():
            if total:
                fig["weight_concentration"].append({"x":f"{name}/{component}","y":value/total})
    contextual=[r for body in store.results("contextual_tools") for r in body["records"]]
    summary={"historical_models":len(ladder["rows"]),"mean_ablation_heads":len({(r["layer"],r["head"]) for r in head_mean}),
             "head_pairs":len(pairs),"induction_causal_cases":len(induction),"weight_spectra":len(drift),
             "assisted_arms":grouped,"contextual_tool_cases":len(contextual),
             "contextual_tool_checks_passed":sum(r["correct"] for r in contextual)}
    write_json(output/"SUMMARY.json",summary)
    write_json(output/"HEAD_INTERACTIONS.json",pairs)
    write_json(output/"INDUCTION_CAUSAL.json",induction)
    write_json(output/"WEIGHT_SPECTRA.json",drift)
    return summary
