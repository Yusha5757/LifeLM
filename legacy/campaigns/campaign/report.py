"""Numeric summaries, publication drafts, and compact machine-readable exports."""
from collections import Counter, defaultdict
import html
import json
from pathlib import Path
import random
import statistics
import time

from .assets import APPROVED, MODEL_CONFIG, ROOT, stable_id
from .plot import render
from .search import BASELINE, DOMAINS
from .statistics import calibration, paired, proportion, quantile, selective
from .store import atomic, read_json, write_json
from .telemetry import integrate


def report(store):
    root = store.root
    status = defaultdict(Counter)
    totals = Counter()
    cpu_gpu_time = defaultdict(Counter)
    scores = defaultdict(lambda: [0, 0])
    category_scores = defaultdict(lambda: [0, 0])
    grouped_robustness = defaultdict(dict)
    baseline = defaultdict(lambda: [0, 0., 0, 0])
    perf = []
    interpretable = []
    representations = []
    calibration_next = []
    choice_probs = []
    losses = defaultdict(list)
    historical = defaultdict(lambda: [0., 0])
    research_unavailable = Counter()
    confirm = []
    sensitivity = defaultdict(lambda: [0, 0, 0., 0])
    selected_configs = {}
    benchmark_counts = defaultdict(Counter)
    retrieval_counts = defaultdict(Counter)
    resources = defaultdict(Counter)
    context = []
    # Reservoir sampling keeps review size fixed even when shards contain many records.
    review = []
    review_rng = random.Random(472153)
    seen = 0

    for body in store.results():
        job, meta = body["job"], body["meta"]
        category = job["category"]
        status[category][body["status"]] += 1
        totals.update(meta.get("workload", {}))
        cpu_gpu_time[category]["process_cpu_seconds"] += meta.get("process_cpu_seconds", 0)
        cpu_gpu_time[category]["gpu_worker_seconds"] += meta.get("wall_seconds", 0) if str(meta.get("device", "")).startswith("cuda") else 0
        resources[category]["model_loads"] += int(bool(meta.get("model_load_seconds")))
        resources[category]["model_load_seconds"] += meta.get("model_load_seconds", 0)
        for row in body["records"]:
            if row.get("score") and row["score"]["utility"] is not None:
                s = row["score"]
                kind = row.get("task", "unknown")
                scores[(category, kind)][0] += s["utility"]
                scores[(category, kind)][1] += 1
                if category in {"baseline", "search_screen", "search_promote", "confirmation"}:
                    cfg = row["config_id"]
                    vals = sensitivity[(category, cfg)]
                    vals[0] += s["utility"]
                    vals[1] += 1
                    vals[2] += s["repeated_ngrams"]["4"]
                    vals[3] += int(s["natural_eos"])
                    selected_configs[cfg] = row["requested_config"]
                    if category == "baseline":
                        b = baseline[cfg]
                        b[0] += 1
                        b[1] += s["repeated_ngrams"]["4"]
                        b[2] += int(s["natural_eos"])
                        b[3] += int(s["degenerate"])
                    if category == "confirmation":
                        confirm.append({k: row[k] for k in ("score", "config_id", "item_id", "template", "seed")})
                        seen += 1
                        entry = {"prompt": row["prompt"], "text": row["text"], "target": row["target"],
                                 "id": row["item_id"], "config": cfg, "seed": row["seed"]}
                        if len(review) < 60:
                            review.append(entry)
                        elif (i := review_rng.randrange(seen)) < 60:
                            review[i] = entry
                if category == "robustness":
                    grouped_robustness[row["pair_id"]][row["perturbation"]] = (s["utility"], row["text"].strip())
                if category == "context":
                    context.append({"x": f'{row["context_length"]}/{row["context_position"]}',
                                    "y": s["utility"], "length": row["context_length"], "position": row["context_position"]})
            if category == "performance":
                perf.append(row)
                for observation in [row["warmup"], *row["samples"]]:
                    totals["performance_generated_tokens"] += observation["generated_tokens"]
                    for field in ("physical_tokens", "padding_or_inactive_tokens", "forward_batches", "analytic_forward_flops"):
                        totals[field] += observation.get(field, 0)
            if category == "interpretability":
                interpretable.append(row)
                if row.get("status") == "unavailable":
                    research_unavailable[row.get("reason", "intervention unavailable")] += 1
            if category == "representations":
                representations.append(row)
            if category in {"historical_models", "native_capabilities", "context", "standard_benchmarks"}:
                evidence = row.get("conditional_likelihood", row)
                totals.update({key: evidence.get(key, 0) for key in ("teacher_forced_tokens", "physical_tokens",
                                                                    "forward_batches", "analytic_forward_flops")})
                if "nll" in evidence and isinstance(evidence["nll"], list):
                    calibration_next.extend(zip(evidence["confidence"], evidence["top1"]))
                    for pos, nll in zip(evidence["positions"], evidence["nll"]):
                        losses[min(pos, 2048)].append(nll)
                if category == "historical_models" and row.get("bpb") is not None:
                    h = historical[row["model"]]
                    h[0] += -row["sum_logp"]
                    h[1] += row["raw_bytes"]
            if category == "standard_benchmarks":
                task = job["benchmark"]
                b = benchmark_counts[task]
                b["records"] += 1
                if row.get("status") in {"unscored", "unavailable"}:
                    b["unscored"] += 1
                correct = row.get("correct", row.get("score", {}).get("objective_correct"))
                if correct is not None:
                    b["scored"] += 1
                    b["correct"] += correct
                    if isinstance(row.get("confidence"), (int, float)):
                        choice_probs.append((row["confidence"], correct))
                if "bpb" in row and row["bpb"] is not None:
                    b["nll"] += -row["sum_logp"]
                    b["bytes"] += row["raw_bytes"]
            if category in {"tools", "retrieval"}:
                label = row["provenance"]
                category_scores[label][0] += bool(row.get("correct"))
                category_scores[label][1] += 1
                if category == "retrieval":
                    k = stable_id(job.get("lookup_config", {}))
                    r = retrieval_counts[k]
                    r["answerable" if row["answerable"] else "negative"] += 1
                    r["false_support"] += row["false_support"]
                    r["correct"] += row["correct"]
                    r["fidelity"] += row["fidelity"]
                    for field in ("recall_at_k", "precision_at_k", "reciprocal_rank", "ndcg"):
                        r[field] += row[field] or 0

    telemetry = root / "telemetry" / "samples.jsonl"
    energy = integrate(telemetry)
    environment = read_json(root / "environment" / "runtime.json") if (root / "environment" / "runtime.json").exists() else {}
    session = read_json(root / "environment" / "session.json") if (root / "environment" / "session.json").exists() else {}
    benchmark_manifest = read_json(root / "manifests" / "standard_benchmarks.json") if (root / "manifests" / "standard_benchmarks.json").exists() else {}
    lock = read_json(root / "manifests" / "confirmation_lock.json") if (root / "manifests" / "confirmation_lock.json").exists() else {}
    nomination_count = len({candidate["config_id"] for candidate in lock.get("nominations", {}).values()})
    locked_seeds = lock.get("seeds", [])
    seed_expectations = {stable_id(BASELINE): locked_seeds[:1]}
    seed_expectations.update({candidate["config_id"]: locked_seeds if candidate["settings"]["temperature"] else locked_seeds[:1]
                              for candidate in lock.get("nominations", {}).values()})
    confirm_result = paired(confirm, stable_id(BASELINE), lock.get("item_ids", ()), locked_seeds,
                            alpha=.05/max(1, nomination_count), seed_expectations=seed_expectations)
    cpu_candidates = defaultdict(dict)
    for body in store.results("cpu_confirmation"):
        for row in body["records"]:
            if row.get("score", {}).get("utility") is not None:
                cpu_candidates[row["config_id"]][row["item_id"]] = row["score"]["utility"]
    approved_ids = {}
    for name, data in lock.get("nominations", {}).items():
        cid = data["config_id"]
        results = confirm_result.get(cid, {})
        interval = results.get("clustered_ci", {}).get("interval")
        baseline_id = stable_id(BASELINE)
        cpu_baseline = cpu_candidates.get(baseline_id, {})
        cpu_candidate = cpu_candidates.get(cid, {})
        cpu_confirmed = bool(cpu_baseline and cpu_candidate.keys() == cpu_baseline.keys()
                             and statistics.mean(cpu_candidate.values()) >= statistics.mean(cpu_baseline.values()))
        if results.get("coverage_complete") and interval and interval[0] > 0 and cpu_confirmed:
            approved_ids[name] = cid
    presets = {"development_nominations": lock.get("nominations", {}),
               "passed_confirmation_criteria": approved_ids, "deployment": "Existing preset retained pending user review",
               "cpu_smoke_utility_by_configuration": dict(cpu_candidates)}
    coverage = read_json(root / "manifests" / "CONFIGURATION_INVENTORY.json") if (root / "manifests" / "CONFIGURATION_INVENTORY.json").exists() else {"parameters": {}}
    for key, details in coverage["parameters"].items():
        values = {json.dumps(cfg.get(key, details.get("default"))) for cfg in selected_configs.values()}
        details.update(observed_values=sorted(values), coverage_status=(
            "varied in generation" if len(values) > 1 else "listed with planned domain" if key in DOMAINS
            else "not varied in native generation"))
    expected_categories = {"correctness", "pilot", "baseline", "historical_models", "historical_generation",
                           "native_capabilities", "search_screen", "search_promote", "confirmation",
                           "cpu_confirmation", "standard_benchmarks", "interpretability", "representations",
                           "context", "robustness", "performance", "numerical_sensitivity", "tools", "retrieval"}
    job_counts = Counter()
    ledger_path = root / "job_ledger.jsonl"
    planned_jobs = set()
    if ledger_path.is_file():
        for line in ledger_path.open():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            job_counts[event["event"]] += 1
            if event["event"] == "scheduled":
                planned_jobs.add(event["job_id"])
    unsupported = {key: "No verified completed shard. Inspect job ledger, elapsed phase budget and run mode."
                   for key in sorted(expected_categories - {k for k,v in status.items() if v["completed"]})}
    resource = {"workload": dict(totals), "ledger_event_counts": dict(job_counts),
                "unique_scheduled_jobs": len(planned_jobs), "committed_jobs": len(store.index), "training_tokens": 0, "optimizer_updates": 0,
                "category_time": dict(cpu_gpu_time), "category_loads": dict(resources),
                "allocated_gpu_device_hours": len(environment.get("devices", [])) * session.get("experiment_seconds", 0) / 3600,
                "notebook_hours_through_experiment_end": session.get("experiment_seconds", 0) / 3600,
                "kaggle_account_hours": None, "session": session}
    benchmarks = benchmark_manifest.copy()
    for name, value in benchmarks.items():
        counts = benchmark_counts[name]
        value["observations"] = dict(counts)
        if counts["scored"]:
            value["accuracy"] = proportion(counts["correct"], counts["scored"])
        if counts["bytes"]:
            import math
            value["bits_per_byte"] = counts["nll"] / (counts["bytes"] * math.log(2))
        value["execution"] = ("scored" if counts["scored"] or counts["bytes"] else
                              "available but not scored within budget" if value["status"] == "available" else "unavailable")
    reliability = calibration(calibration_next)
    selective_curve = selective(choice_probs)
    fig = defaultdict(list)
    for key, values in historical.items():
        import math
        fig["historical_bpb"].append({"x": key, "y": values[0] / (values[1] * math.log(2))})
    for (category, cfg), row in sensitivity.items():
        if category == "search_screen":
            fig["search_sensitivity"].append({"x": cfg, "y": row[0]/row[1]})
    for cfg, values in baseline.items():
        fig["repetition"].append({"x": cfg[:9], "y": values[1]/values[0]})
    for (category, kind), (correct, n) in scores.items():
        if category == "baseline" and n:
            fig["native_capabilities"].append({"x": kind, "y": correct/n})
    for cfg, result in confirm_result.items():
        ci = result["clustered_ci"]["interval"]
        if ci:
            fig["confirmation"].append({"x": cfg[:9], "y": result["utility_delta"], "low": ci[0], "high": ci[1]})
    for name, row in benchmarks.items():
        if "accuracy" in row:
            ci = row["accuracy"]["wilson_95"]
            fig["benchmark_accuracy"].append({"x": name, "y": row["accuracy"]["value"], "low": ci[0], "high": ci[1]})
    for row in perf:
        stats = [sample["tokens_per_second"] for sample in row["samples"]]
        distributions = {"throughput_tokens_per_second": stats,
                         "batch_end_to_end_seconds": [sample["seconds"] for sample in row["samples"]],
                         "ttft_seconds": [n for sample in row["samples"] for n in sample.get("ttft_seconds", [])],
                         "decode_step_seconds": [n for sample in row["samples"] for n in sample.get("decode_step_seconds", [])]}
        row["quantiles"] = {key: {"n": len(values), "p50": quantile(values, .5), "p90": quantile(values, .9),
                                 "p95": quantile(values, .95)} for key, values in distributions.items()}
        fig["performance"].append({"x": f'{row["precision"]}/{row["batch"]}/{row["prompt_length"]}/{row["output_length"]}',
                                   "y": statistics.mean(stats), "low": min(stats), "high": max(stats)})
    for row in interpretable:
        name = row["intervention"]
        if name == "head" and row.get("delta_nll") is not None:
            fig["heads"].append({"x": f'{row["layer"]}/{row["head"]}', "y": row["delta_nll"]})
        if name == "block" and row.get("delta_nll") is not None:
            fig["blocks"].append({"x": row["layer"], "y": row["delta_nll"]})
        if name in {"patch", "patch_control"} and row.get("delta_nll") is not None:
            fig["patching"].append({"x": f'{name}/{row["layer"]}', "y": row["delta_nll"]})
        for lens in row.get("layers", []):
            if isinstance(lens, dict):
                fig["logit_lens"].append({"x": lens["layer"], "y": lens["target_rank"]})
        for a in row.get("attention", []):
            fig["attention_entropy"].append({"x": f'{row["layer"]}/{a["head"]}/{a["position"]}', "y": a["entropy"]})
    for result in representations:
        for layer in result["representation"]:
            fig["representations"].append({"x": layer["layer"], "y": layer["centered_linear_cka"], "group": result["other"]})
    for name, (correct, n) in category_scores.items():
        a = proportion(correct, n)
        fig["tools"].append({"x": name, "y": a["value"], "low": a["wilson_95"][0], "high": a["wilson_95"][1]})
    for variant, values in retrieval_counts.items():
        if values["negative"]:
            a = proportion(values["false_support"], values["negative"])
            fig["retrieval"].append({"x": variant[:8], "y": a["value"], "low": a["wilson_95"][0], "high": a["wilson_95"][1]})
    robust = defaultdict(list)
    for variants in grouped_robustness.values():
        original = variants.get("original")
        if original:
            for name, (utility, text) in variants.items():
                if name != "original":
                    robust[name].append((utility - original[0], text != original[1]))
    robustness = {name: {"pairs": len(values), "utility_delta": statistics.mean(x for x, _ in values),
                         "answer_flip_rate": statistics.mean(y for _, y in values)} for name, values in robust.items()}
    fig["robustness"] = [{"x": name, "y": row["utility_delta"]} for name, row in robustness.items()]
    fig["context"] = context
    fig["reliability"] = [{"x": r["confidence"], "y": r["accuracy"]} for r in reliability["bins"] if r["n"]]
    fig["risk_coverage"] = [{"x": r["coverage"], "y": r["risk"]} for r in selective_curve]
    fig["loss_position"] = [{"x": pos, "y": statistics.mean(values)} for pos, values in sorted(losses.items())]
    for device, totals_for_device in energy["devices"].items():
        fig["gpu_energy"].append({"x": device[-8:], "y": totals_for_device["energy_kwh"]})
    if telemetry.is_file():
        for i, line in enumerate(telemetry.open()):
            if i % 4:
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                continue
            for gpu in sample["gpu"]:
                group = str(gpu["index"])
                for metric, field in (("gpu_utilization", "utilization.gpu"), ("board_power", "power.draw")):
                    fig[metric].append({"x": sample["seconds"], "y": gpu[field], "group": group})

    stats = {"next_token_calibration": reliability, "choice_calibration": calibration(choice_probs),
             "choice_risk_coverage": selective_curve, "robustness": robustness,
             "retrieval": {k: dict(v) | {"false_support_proportion": proportion(v["false_support"], v["negative"])}
                           for k, v in retrieval_counts.items()}}
    from .expansion_report import augmentation
    expanded_coverage = augmentation(store, fig)
    overall = approved_ids.get("overall")
    history_summary = {"new_common_text": {k: {"nll_nats": v[0], "roundtrip_bytes": v[1]} for k, v in historical.items()},
                       "archived": read_json(ROOT / "HISTORICAL_RESOURCE_EVIDENCE.json").get("archived_metrics", {})
                       if (ROOT / "HISTORICAL_RESOURCE_EVIDENCE.json").is_file() else {},
                       "coverage": "Fresh scores cover allowed inputs. Earlier statistical metrics are archive aggregates."}
    output = {"categories": {k: dict(v) for k, v in status.items()}, "unverified_categories": unsupported,
              "unavailable_research_cases": dict(research_unavailable), "coverage_expansion": expanded_coverage, "resources": resource,
              "checkpoint_hashes": {k: v[1] for k, v in APPROVED.items()}, "benchmarks": benchmarks,
              "published": False, "final_model": "FCL-03 Final", "configuration_change_proposed": overall is not None,
              "recommendation_requiring_review": overall, "review_rows": len(review)}
    for filename, value in {
        "FINAL_SUMMARY.json": output, "RECOMMENDED_PRESETS.json": presets, "BENCHMARK_SUMMARY.json": benchmarks,
        "HISTORICAL_MODEL_COMPARISON.json": history_summary, "CONFIGURATION_COVERAGE.json": coverage,
        "RESOURCE_USAGE_SUMMARY.json": resource, "ENERGY_ACCOUNTING.json": energy,
        "FINAL_CONFIRMATION_RESULTS.json": confirm_result, "statistics/calibration_and_intervals.json": stats,
        "statistics/figure_data.json": dict(fig), "statistics/performance.json": perf,
        "configuration_search/summary.json": [{"stage": c, "config": q, "utility": a/n, "n": n, "repeat4": r/n, "eos": e/n}
                                              for (c, q), (a, n, r, e) in sensitivity.items()],
        "BEST_OVERALL_CONFIG.json": {"proposed": selected_configs.get(overall), "deployed": BASELINE,
                                     "decision": presets["deployment"]},
    }.items():
        write_json(root / filename, value)
    for category, totals in status.items():
        write_json(root / "indices" / f"{category}.json", {"status": dict(totals),
                   "shards": [summary for summary in store.index.values() if summary["category"] == category]})
    review_rng.shuffle(review)
    write_json(root / "manual_review" / "blinded.json", [{"review_id": i, "prompt": r["prompt"], "response": r["text"],
                                                          "reference": r["target"]} for i, r in enumerate(review)])
    write_json(root / "manual_review" / "identity_map.json", [{"review_id": i, "item_id": r["id"],
                                                               "configuration": r["config"], "seed": r["seed"]} for i, r in enumerate(review)])
    atomic(root / "manual_review" / "RUBRIC.md", b"# Reviewer rubric\n\nScore correctness, relevance and completeness from 0 to 2. Flag repetition and major errors. Keep the identity map closed until annotation is complete.\n")
    figures = render(root)
    website = {"architecture": MODEL_CONFIG | {"parameters": 99_631_744}, "final_model": output["final_model"],
               "benchmark_results": [{"name": k, "execution": v["execution"], "accuracy": v.get("accuracy")} for k, v in benchmarks.items()],
               "native_capabilities": fig["native_capabilities"], "checkpoint_bpb": fig["historical_bpb"],
               "ablation": fig["heads"], "performance": fig["performance"], "presets": presets["passed_confirmation_criteria"],
               "resources": {"hours": resource["notebook_hours_through_experiment_end"], "device_hours": resource["allocated_gpu_device_hours"]},
               "provenance": "Private campaign output, pending release review", "training_tokens": 0}
    write_json(root / "website_exports" / "experiment_data.json", website)

    notes = [
        "Synthetic exact scorers measure reference compliance. Semantic relevance and completeness use diagnostic proxies.",
        "Benchmark contamination is unknown. Likelihood scoring uses a transparent adapter and requires independent harness parity verification.",
        "Original training material, legacy pickle artifacts, and unapproved checkpoints were omitted from Kaggle inputs.",
        "Board-energy totals cover sampled intervals only. CPU and whole-system energy are unknown.",
        "Generation samples and review files require privacy review before external presentation.",
        "Configurations require matched held-out results and a CPU deployment-engine check before recommendation.",
    ]
    report_lines = ["# LifeLM final experiment report", "", f"Run mode **{session.get('mode', 'unknown')}**.",
                    "", "FCL-03 Final has 99,631,744 parameters and a native context of 2,048 tokens.", "", "## Job outcomes", ""]
    for cat, count in sorted(status.items()):
        report_lines.append(f"- {cat.replace('_', ' ').title()} — " + ", ".join(f"{v} {k}" for k, v in sorted(count.items())))
    report_lines += ["", "## Benchmark availability", ""]
    for name, row in benchmarks.items():
        result = row.get("accuracy", {})
        suffix = f", {result['success']}/{result['n']} scored correct" if result else ""
        explanation = " — " + row["reason"] if row.get("reason") else ""
        report_lines.append(f"- {name} — {row['execution']}{suffix}{explanation}")
    report_lines += ["", "## Unevaluated categories", ""] + [f"- {key.replace('_', ' ')} — {reason}" for key, reason in unsupported.items()]
    report_lines += ["", "## Interpretation limits", ""] + ["- " + note for note in notes]
    text = "\n".join(report_lines) + "\n"
    atomic(root / "FINAL_EXPERIMENT_REPORT.md", text.encode())
    atomic(root / "RELEASE_LIMITATIONS.md", ("# Release limitations\n\n" + "\n".join("- " + s for s in notes) + "\n").encode())
    atomic(root / "README_RESULTS.md", b"# Results\n\nThe JSON summaries and report index the gzip-compressed, checksummed evidence under shards. See RESULTS_MANIFEST.json and CHECKSUMS.sha256. The reproducibility code can regenerate reports and figures without model weights.\n")
    model_card = f"# LifeLM model card draft\n\nLifeLM is an educational language-model research playground. FCL-03 Final is a 99,631,744-parameter decoder-only Transformer with 16 layers, ten attention heads per layer, RoPE, RMSNorm, SwiGLU, and a frozen 16,384-token BPE tokenizer. Its checkpoint SHA-256 is `{APPROVED['final'][1]}`.\n\nPretraining and successive fine-tuning preceded checkpoint selection. The historical resource evidence lists recoverable run receipts. This study used inference only. Benchmark results, generation, tool and retrieval outcomes, performance and board-energy evidence are reported alongside their coverage. The model can emit unsupported or incomplete text and is intended for supervised educational use.\n"
    atomic(root / "MODEL_CARD_DRAFT.md", model_card.encode())
    svg = []
    for entry in figures:
        if entry["status"] == "generated":
            svg.append((root / entry["files"][0]).read_text())
    html_report = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>LifeLM experiment report</title>'
                   '<meta name="viewport" content="width=device-width"><style>body{margin:2rem auto;max-width:64rem;'
                   'font:16px system-ui;padding:0 1rem;color:#172335}pre{font:inherit;white-space:pre-wrap;'
                   'line-height:1.55}svg{max-width:100%;height:auto;border-top:1px solid #ddd}</style>'
                   '<main><h1>LifeLM experiment report</h1><pre>' + html.escape("\n".join(report_lines[2:])) +
                   '</pre>' + "".join(svg) + '</main></html>')
    atomic(root / "FINAL_EXPERIMENT_REPORT.html", html_report.encode())
    return output
