"""Paired summaries without reloading models or conflating historical observations."""
from collections import Counter, defaultdict
import math
from pathlib import Path
import random
import statistics

import numpy as np

from campaign.assets import stable_id
from campaign.plot import svg_heads, svg_series
from campaign.store import atomic, write_json

from .evidence import digest


def intervals(values, *, draws=5000, seed=380217):
    """Independent item clusters, with repeated seeds averaged before resampling."""
    x = np.asarray(values,dtype=float)
    n = len(x)
    if not n:
        return {"n":0}
    center = float(x.mean())
    if n < 2:
        return {"n":n,"mean":center,"ci95":None,"paired_d":None,"p_sign_flip":None}
    rng = np.random.default_rng(seed)
    boot = np.concatenate([x[rng.integers(0,n,(min(100,draws-i),n))].mean(1) for i in range(0,draws,100)])
    null = np.concatenate([(x * rng.choice((-1,1),size=(min(100,draws-i),n))).mean(1)
                           for i in range(0,draws,100)])
    p = (np.count_nonzero(np.abs(null) >= abs(center) - 1e-12)+1)/(draws+1)
    sd = x.std(ddof=1)
    return {"n":n,"mean":center,"ci95":np.quantile(boot,[.025,.975]).tolist(),"paired_d":float(center/sd) if sd else None,
            "p_sign_flip":float(p)}


def holm(rows):
    indexed = sorted((r for r in rows if r.get("p_sign_flip") is not None),key=lambda r:r["p_sign_flip"])
    last = 0.
    for i,row in enumerate(indexed):
        last = max(last,min(1.,(len(indexed)-i)*row["p_sign_flip"]))
        row["p_holm"] = last
    return rows


def category_rows(store, category):
    for shard in store.results(category):
        if shard["status"] == "completed":
            yield from shard["records"]


def ranking(store, category, cases, seeds, configurations):
    wanted = {(r["id"],s) for r in cases for s in seeds}
    scores = defaultdict(dict)
    for row in category_rows(store,category):
        if row.get("score",{}).get("utility") is not None and row.get("stop") not in {"time_limit","cancelled"}:
            scores[row["config_id"]][(row["item_id"],row["seed"])] = row
    results = []
    for config in configurations:
        key = stable_id(config)
        rows = scores[key]
        if set(rows) != wanted:
            continue
        selected = list(rows.values())
        results.append({"id":key,"config":config,"n":len(rows),
                        "utility":statistics.mean(r["score"]["utility"] for r in selected),
                        "degeneration":statistics.mean(r["score"]["degenerate"] for r in selected),
                        "seconds":statistics.mean(r["generation_seconds"] for r in selected)})
    return sorted(results,key=lambda r:(-r["utility"],r["degeneration"],r["seconds"],r["id"]))


def confirmation(store, lock):
    if not lock:
        return {"status":"no selection lock","candidates":[]}
    candidates = lock["candidate_settings"]
    base = lock["baseline"]
    expected = {(item,seed) for item in lock["item_ids"] for seed in lock["seeds"]}
    grouped = defaultdict(dict)
    outputs = defaultdict(list)
    for row in category_rows(store,"search_confirmation"):
        if row.get("score",{}).get("utility") is not None and row.get("stop") not in {"time_limit","cancelled"}:
            grouped[row["config_id"]][(row["item_id"],row["seed"])] = row
            if row["seed"] == lock["seeds"][0]:
                outputs[row["item_id"]].append(row)
    baseline = grouped[stable_id(base)]
    decisions = []
    for cfg in candidates:
        key = stable_id(cfg)
        rows = grouped[key]
        both = sorted(set(rows)&set(baseline)&expected)
        if not both:
            decisions.append({"id":key,"complete":False,"n":0})
            continue
        effects = defaultdict(list)
        seeds = defaultdict(list)
        degenerations = defaultdict(list)
        for item,seed in both:
            trial, ref = rows[(item,seed)], baseline[(item,seed)]
            delta = trial["score"]["utility"]-ref["score"]["utility"]
            seeds[seed].append(delta)
            effects[item].append(delta)
            degenerations[item].append(int(trial["score"]["degenerate"])-int(ref["score"]["degenerate"]))
        interval = intervals([statistics.mean(v) for _,v in sorted(effects.items())])
        deg = intervals([statistics.mean(v) for _,v in sorted(degenerations.items())])
        agreement = {s:statistics.mean(v) for s,v in seeds.items()}
        decisions.append({"id":key,"complete":set(rows)&set(baseline) == expected,"matched_item_seed":len(both),
                          "degeneration_delta":deg,"seed_delta":agreement, **interval})
    # Retain the planned family size even if some candidates have no usable confirmation.
    adjusted = []
    for row in decisions:
        if row.get("p_sign_flip") is None:
            adjusted.append({"p_sign_flip":1.0})
        else:
            adjusted.append(row)
    holm(adjusted)
    for row in decisions:
        row["eligible_for_owner_review"] = bool(row["complete"] and row.get("ci95") and row["ci95"][0] > 0
            and row["p_holm"] <= .05 and all(v >= 0 for v in row["seed_delta"].values())
            and row["degeneration_delta"]["mean"] <= .02)
    rng = random.Random(71412)
    review, identities = [], []
    for item in sorted(outputs)[:32]:
        examples = list(outputs[item])
        rng.shuffle(examples)
        if len(examples) < 2:
            continue
        for r in examples:
            blinded = stable_id([item,r["config_id"],"blind"])
            review.append({"id":blinded,"item_id":item,"prompt":r["prompt"],"response":r["text"],
                           "accuracy_1_to_5":None,"instruction_following_1_to_5":None})
            identities.append({"id":blinded,"config":r["config_id"]})
    write_json(store.root/"manual_review"/"BLINDED.json",review)
    write_json(store.root/"manual_review"/"IDENTITY.json",identities)
    return {"status":"fresh locked confirmation","candidates":decisions,"preset_changed":False,
            "human_semantic_ratings_collected":0,"blinded_rows":len(review)}


def scientific_summary(store, reused, lock, deadline_check):
    from campaign.telemetry import integrate
    effects = defaultdict(dict)
    grouped_bench = defaultdict(dict)
    failures = Counter()
    contexts = defaultdict(list)
    assisted = defaultdict(dict)
    performance = defaultdict(list)
    representation = defaultdict(list)
    totals = Counter()
    spectral = defaultdict(list)
    drift = defaultdict(Counter)
    numerical = defaultdict(list)
    rows_by_category = Counter()
    benchmark_parity = Counter()
    for group, rows in reused.items():
        grouped_bench[group].update(rows)
        for row in rows.values():
            if "predictions" in row and row.get("ranking") in row["predictions"]:
                benchmark_parity["old_rank_decisions_checked"] += 1
                benchmark_parity["old_rank_decisions_agree"] += (
                    row["correct"] == (row["predictions"][row["ranking"]] == row["answer_index"]))
    for i,shard in enumerate(store.results()):
        if i % 32 == 0:
            deadline_check()
        job = shard["job"]
        cat,kind = job["category"],job["kind"]
        totals["records"] += len(shard["records"])
        totals["worker_seconds"] += shard["meta"].get("wall_seconds",0)
        totals["worker_cpu_seconds"] += shard["meta"].get("process_cpu_seconds",0)
        totals["candidate_tokens_reported_by_generation"] += shard["meta"].get("workload",{}).get("generated_tokens_all_candidates",0)
        if shard["status"] != "completed":
            failures[f"{cat}:{shard['status']}"] += 1
        if cat != "pilot":
            rows_by_category[cat] += len(shard["records"])
        for r in shard["records"]:
            if cat == "pilot":
                continue
            if r.get("status") in {"unscorable","not_aligned","above_context","unavailable"}:
                failures[f"{cat}:{r['status']}"] += 1
            if kind == "perturb" and "delta_per_token" in r:
                op = r["op"]
                ident = (cat,op,r.get("layer",-1),r.get("head",-1),str(r.get("heads","")))
                effects[ident][r["item_id"]] = r.get("interaction_nll",r["delta_per_token"])
            elif kind == "patch" and "rescue_nll" in r:
                effects[(cat,"patch",r["layer"],-1,"")][r["item_id"]] = r["rescue_nll"]
            elif kind == "induction" and "patch_nll_restored" in r:
                ident = (cat+"_"+r["task"],r["control"],r["head"][0],r["head"][1],"")
                effects[ident][str(r["seed"])] = r["patch_nll_restored"]
            elif kind == "benchmark" and r.get("status") == "scored":
                name = job["benchmark"]
                grouped_bench[(name,job["model"])][r["item_id"]] = {k:r[k] for k in ("item_id","correct","bpb","raw_bytes","sum_logp") if k in r}
                if r.get("sequence_oracle_parity"):
                    oracle = r["sequence_oracle_parity"]
                    benchmark_parity["independent_sequence_oracle_cases"] += 1
                    benchmark_parity["independent_raw_argmax_agrees"] += oracle["raw_argmax_agrees"]
                    benchmark_parity["independent_logp_within_0_02"] += oracle["max_abs_logp_error"] <= .02
                if "options" in r:
                    scores = r["options"]
                    for rank, col in (("raw","sum_logp"),("characters","char_normalized"),("tokens","token_normalized")):
                        benchmark_parity["new_rank_decisions_checked"] += 1
                        benchmark_parity["new_rank_decisions_agree"] += max(range(len(scores)),key=lambda j:scores[j][col]) == r["predictions"][rank]
            elif kind == "context" and "margin" in r:
                contexts[(cat,r["length"],r["position"],r["fixture"],r["family"])].append(r)
            elif kind == "tools" and "strict_correct" in r:
                assisted[(r["arm"], r["fixture"])][(r["item_id"],r["seed"])] = r
            elif kind == "efficiency":
                performance[str(r["cached"])].append(r)
            elif kind == "spectrum":
                spectral[(job["model"],r["rank_requested"])].append(r)
            elif kind == "drift":
                part = drift[(job["model"],r["component"])]
                part["n_parameters"] += 1
                part["delta_squared"] += r["delta_energy"]
                part["reference_squared"] += r["reference_norm"]**2
            elif kind == "numerical":
                numerical[r["op"]].append(r)
            elif kind == "cross_cka":
                representation[(job["model"],r["layer"])].append(r["centered_linear_cka"])
    families = defaultdict(list)
    for idx, (key,observations) in enumerate(sorted(effects.items())):
        if idx % 12 == 0:
            deadline_check()
        cat,op,layer,head,pair = key
        family = (cat,op) if cat != "components" else (cat,"all_components")
        families[family].append({"category":cat,"operation":op,"layer":layer,"head":head,"pair":pair,
                                **intervals([v for _,v in sorted(observations.items())])})
    all_effects = [row for f in families.values() for row in holm(f)]
    bench = {}
    for name,key in sorted(grouped_bench):
        observations = grouped_bench[(name,key)]
        baseline = grouped_bench.get((name,"final"),{})
        matched = sorted(observations.keys() & baseline.keys())
        accuracy_pairs, bpb_pairs, raw_correct, weight = [], [], [], []
        for ident,r in observations.items():
            if isinstance(r.get("correct"),bool):
                raw_correct.append(int(r["correct"]))
            if r.get("bpb") is not None and r.get("raw_bytes"):
                weight.append((r["bpb"],r["raw_bytes"]))
        for ident in matched:
            a,b = observations[ident],baseline[ident]
            if isinstance(a.get("correct"),bool) and isinstance(b.get("correct"),bool):
                accuracy_pairs.append(int(a["correct"])-int(b["correct"]))
            if a.get("bpb") is not None and b.get("bpb") is not None:
                bpb_pairs.append(a["bpb"]-b["bpb"])
        bench.setdefault(name,{})[key] = {"n":len(observations),"reused_production":sum("production_job_id" in r for r in observations.values()),
                                          "accuracy":statistics.mean(raw_correct) if raw_correct else None,
                                          "observations_with_label":len(raw_correct),
                                          "byte_weighted_bpb":sum(v*n for v,n in weight)/sum(n for _,n in weight) if weight else None,
                                          "accuracy_vs_final":intervals(accuracy_pairs),
                                          "document_bpb_vs_final":intervals(bpb_pairs)}
    for name, models in bench.items():
        for metric in ("accuracy_vs_final","document_bpb_vs_final"):
            holm([record[metric] for key,record in models.items() if key != "final"])
    context_report = []
    for k, rs in sorted(contexts.items()):
        cat,length,pos,fixture,family = k
        dec = [r for r in rs if "strict_correct" in r]
        context_report.append({"category":cat,"length":length,"position":pos,"fixture":fixture,"family":family,
                               "likelihood_margin":intervals([r["margin"] for r in rs]),
                               "strict_exact":statistics.mean(r["strict_correct"] for r in dec) if dec else None,
                               "answer_line_exact":statistics.mean(r["answer_line_correct"] for r in dec) if dec else None,
                               "decoded_n":len(dec)})
    tool_report = {}
    for (arm,fixture), rs in sorted(assisted.items()):
        native = assisted.get(("native",fixture),{})
        paired = defaultdict(list)
        for key,r in rs.items():
            if key in native:
                paired[key[0]].append(int(r["strict_correct"])-int(native[key]["strict_correct"]))
        tool_report[f"{arm}:{fixture}"] = {"n":len(rs),"strict_exact":statistics.mean(r["strict_correct"] for r in rs.values()),
                                          "answer_line_exact":statistics.mean(r["answer_line_correct"] for r in rs.values()),
                                          "false_support":statistics.mean(r["false_support"] for r in rs.values()),
                                          "paired_strict_delta_vs_native":intervals([statistics.mean(v) for v in paired.values()])}
    out = store.root
    conf = confirmation(store,lock)
    energy = integrate(out/"telemetry"/"samples.jsonl")
    write_json(out/"EFFECTS.json",all_effects)
    write_json(out/"MATCHED_BENCHMARKS.json",bench)
    write_json(out/"BENCHMARK_SCORER_PARITY.json",dict(benchmark_parity) | {"external_lm_eval_run":False})
    write_json(out/"CONTEXT_RESULTS.json",context_report)
    write_json(out/"ASSISTED_RESULTS.json",tool_report)
    write_json(out/"CONFIRMATION_RESULTS.json",conf)
    write_json(out/"RESOURCE_ACCOUNTING.json",{"totals":dict(totals),"gpu_power_integration":energy,
                    "performance":{k:{"n":len(rs),"median_seconds":statistics.median(r["seconds"] for r in rs),
                        "decode_throughput_including_prefill":sum(r["generated_tokens"] for r in rs)/sum(r["seconds"] for r in rs)}
                        for k,rs in performance.items()}})
    repr_summary = [{"model":m,"layer":i,"mean_cka":statistics.mean(x),"n_panels":len(x)}
                    for (m,i),x in sorted(representation.items())]
    write_json(out/"REPRESENTATION_SUMMARY.json",repr_summary)
    write_json(out/"SPECTRA_AND_DRIFT_SUMMARY.json",{
        "spectra":[{"model":model,"rank_requested":rank,"matrix_count":len(rs),
                    "mean_captured_energy":statistics.mean(r["captured_energy"] for r in rs),
                    "median_stable_rank_estimate":statistics.median(r["stable_rank_estimate"] for r in rs)}
                   for (model,rank),rs in sorted(spectral.items())],
        "component_drift":[{"model":model,"component":component,**part,
                            "relative_parameter_norm":math.sqrt(part["delta_squared"]/part["reference_squared"])
                            if part["reference_squared"] else None}
                           for (model,component),part in sorted(drift.items())]})
    write_json(out/"NUMERICAL_SUMMARY.json",{op:{"n":len(rs),"finite":sum(bool(r["finite"]) for r in rs),
               "max_abs_logit_error":max((r["max_error"] for r in rs if r.get("max_error") is not None),default=None),
               "mean_top_token_agreement":statistics.mean(r["top_token_agreement"] for r in rs if r.get("finite"))
               if any(r.get("finite") for r in rs) else None} for op,rs in sorted(numerical.items())})
    write_json(out/"OUTCOMES.json",{"rows_by_category":dict(rows_by_category),"failures_and_limits":dict(failures),
                                  "confirmation":conf,"total":dict(totals)})
    render(out,all_effects,bench,context_report,tool_report,repr_summary)


def render(out, effects, benches, contexts, tools, representations):
    fig = out/"figures"
    for operation in ("head_zero","head_mean"):
        rows = {(r["layer"],r["head"]):r["mean"] for r in effects
                if r["category"] == "heads" and r["operation"] == operation and r.get("n")}
        if rows:
            points = [{"x":f"{l}/{h}","y":v} for (l,h),v in rows.items()]
            atomic(fig/(operation+".svg"),svg_heads(points,title=f"{operation} · paired NLL change per target token").encode())
    for category,title,ylabel in (("components","Transformer components","NLL change per target token"),
                                  ("activation_patching","Activation patches","NLL restored")):
        points = [{"x":r["layer"],"y":r["mean"],"group":r["operation"],**(
                   {"low":r["ci95"][0],"high":r["ci95"][1]} if r.get("ci95") else {})}
                  for r in effects if r["category"] == category and r.get("n")]
        if points:
            atomic(fig/(category+".svg"),svg_series(title,"block",ylabel,points).encode())
    if representations:
        groups = {r["model"] for r in representations}
        selected = set(sorted(groups)[:5]) | {"final","s075"}
        points = [{"x":r["layer"],"y":r["mean_cka"],"group":r["model"]}
                  for r in representations if r["model"] in selected]
        atomic(fig/"cross_checkpoint_cka.svg",svg_series("Representations relative to Base","block","centered linear CKA",points).encode())
    reference = [(str(n),r["final"]["accuracy"],"Final") for n,r in benches.items()
                 if "final" in r and r["final"]["accuracy"] is not None]
    if reference:
        atomic(fig/"final_benchmarks.svg",svg_series("Matched benchmarks · Final","benchmark","accuracy",[{"x":x,"y":y,"group":g} for x,y,g in reference]).encode())
    cm = defaultdict(list)
    for row in contexts:
        if row["category"] == "context" and row["likelihood_margin"].get("n"):
            cm[row["length"]].append(row["likelihood_margin"]["mean"])
    if cm:
        points = [(n,statistics.mean(v),"all fixtures") for n,v in sorted(cm.items())]
        atomic(fig/"context_margin.svg",svg_series("Context · per-token likelihood margin","input tokens","mean log probability margin",[{"x":x,"y":y,"group":g} for x,y,g in points]).encode())
    if tools:
        points = [(k,v["strict_exact"],k) for k,v in sorted(tools.items())]
        atomic(fig/"assisted_accuracy.svg",svg_series("Assisted generation · strict scoring","arm and fixture","accuracy",[{"x":x,"y":y,"group":g} for x,y,g in points]).encode())
