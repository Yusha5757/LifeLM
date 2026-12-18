"""Preregistered goals, independent panels and tiered episode construction."""
from itertools import islice, product
import random

from campaign.assets import stable_id
from campaign.assisted import items as assisted_items
from campaign.search import BASELINE

SEEDS = (2081, 4051, 6869)
FAMILIES = ("registry", "interval", "movement", "language")
BENCH_LIMITS = {"piqa":64, "boolq":64, "sciq":64, "lambada":64, "blimp":134, "winogrande":64,
                "truthfulqa_mc":64, "wikitext":12, "gsm8k":32,
                "arc_easy":128, "arc_challenge":128, "hellaswag":128, "mmlu":228}
LABELS = ("red", "blue", "green", "white", "black", "gray")
SCHEDULING = {"perturb": 0.035, "patch": 0.10, "induction": 0.080, "context": .16,
              "benchmark": .10, "generation": .017, "tools": .032, "representation": .08,
              "numerical": .12, "spectrum": .20, "drift": .25, "efficiency": .06,
              "cross_cka": .08, "gate": 1.0}
VERSION = "supplement-v1"
CORE_EXPANSION_WAVES = 6
OPTIONAL_WAVES = 18


def chunks(values, n):
    for i in range(0, len(values), n):
        yield values[i:i+n]


def language_cases(namespace, count, start=0):
    result = []
    for i in range(start, start + count):
        rnd = random.Random(f"{VERSION}:{namespace}:{i}")
        key = f"{rnd.choice(('Mira', 'Omar', 'Lina', 'Nora', 'Kian', 'Tariq'))}-{rnd.randrange(1000, 9999)}"
        number, other = rnd.sample(range(14, 97), 2)
        a, b = rnd.sample(LABELS, 2)
        f = i % 4
        fmt, answer, foil = [
            (f"The registry marks crate {key} as {{value}} copper. Crate {key} is marked:", a+" copper", b+" copper"),
            (f"The duration for station {key} is {{value}} minutes. The measured duration is:", f"{number} minutes", f"{other} minutes"),
            (f"Courier {key} was sent to the {{value}} wing. The courier was sent to the:", a+" wing", b+" wing"),
            (f"The label on sample {key} reads {{value}} glass. The label reads:", a+" glass", b+" glass"),
        ][f]
        clean, corrupt = (str(number), str(other)) if f == 1 else (a, b)
        result.append({"id": f"{namespace}-{i:04d}", "family": FAMILIES[f], "prompt": fmt.format(value=clean),
                       "counterfactual": fmt.format(value=corrupt), "answer": answer, "foil": foil})
    return result


def generation_cases(namespace, count):
    result = []
    for i in range(count):
        rnd = random.Random(f"{VERSION}:{namespace}:{i}")
        a, b = rnd.sample(range(103, 998), 2)
        key = f"{rnd.choice(('Neral','Pavin','Belra','Doras'))}-{rnd.randrange(1000, 9999)}"
        color = rnd.choice(LABELS)
        kind = i % 4
        conf = namespace == "confirm"
        questions = (
            (f"A ledger shows {a} entries and {b} are appended. State just the total." if conf else
             f"What is {a} plus {b}? Answer with a number only.", str(a+b), "numeric"),
            (f"The inventory lists {a+b} items before {b} are removed. How many remain? Use a single number." if conf else
             f"Compute {a+b} minus {b}. Reply with a number only.", str(a), "numeric"),
            (f"The route card identifies {key}'s compartment as {color}. Report the compartment color only." if conf else
             f"The box labeled {key} is {color}. What color is it? Give one word.", color, "exact"),
            (f"The manifest lists the depot building as brick. What is the assigned code for {key}? Write unknown if absent." if conf else
             f"Only the date was recorded for {key}. What is its color? Say unknown if unavailable.", "unknown", "exact"),
        )
        q, answer, score_kind = questions[kind]
        result.append({"id": f"sup-{namespace}-{i:04d}", "family": str(kind), "template": f"{namespace}-{kind}",
                       "task": "supplement_generation", "prompt": q, "answer": answer, "kind": score_kind})
    return result


def context_cases(repeats, offset=0):
    rows = []
    for i, length, position, fixture, family in product(range(offset, offset+repeats), (128,512,1024,1800),
                                                         (.1,.5,.9), ("clean","near_miss","conflict","missing"), range(3)):
        key = f"desk X{i:03d}{family}"
        ordinal = i*200+family*13+length
        answer, foil = ((str(ordinal+73), str(ordinal+97)), ("blue canvas", "red canvas"),
                        ("west corridor", "east corridor"))[family]
        fact = f" The entry for {key} is {answer}."
        corrupt = f" The entry for {key} is {foil}."
        near_misses = 1 if i % 2 == 0 else 4
        distractor = ("".join(f" The entry for desk Y{i:03d}{family}{n} is {foil}." for n in range(near_misses))
                      if fixture == "near_miss" else corrupt if fixture == "conflict" else "")
        gold = "unknown" if fixture in {"missing","conflict"} else answer
        rival = answer if gold == "unknown" else foil
        query = f" What is the entry for {key}? Reply unknown if absent or conflicted. Answer:"
        rows.append({"id":f"ctx-{i}-{length}-{position}-{fixture}-{family}", "family":family, "length":length,
                     "position":position, "fixture":fixture, "evidence":fact if fixture != "missing" else " The entry lists office hours.",
                     "distractor":distractor, "distractors":near_misses if fixture == "near_miss" else int(bool(distractor)), "query":query, "answer":gold, "foil":rival,
                     "kind":"numeric" if family == 0 and gold != "unknown" else "exact", "decode":i % 3 == 0, "seed":6617+i})
    random.Random(81842+offset).shuffle(rows)
    return rows


def make(kind, category, *, model="final", tier=1, cost=1, timeout=120, **fields):
    job = {"kind":kind, "category":category, "model":model, "tier":tier, "cost":cost, "timeout":timeout, **fields}
    return job | {"id": stable_id(job)}


def perturb_jobs(cases, specs, category, tier=1):
    for cc in chunks(cases, 8):
        for ss in chunks(specs, 8):
            yield make("perturb", category, items=cc, specs=ss, tier=tier,
                       cost=len(cc)*len(ss)*2*(2 if ss[0]["op"] == "pair" else 1))


def gen_jobs(cases, configs, category, seeds, tier=1):
    for cfg in configs:
        for seed in seeds:
            for pp in chunks(cases, 16):
                cost = len(pp) * cfg["max_new_tokens"] * cfg.get("candidate_count", 1)
                yield make("generation", category, items=pp, settings=cfg, config_id=stable_id(cfg),
                           seed=seed, batch=8, tier=tier, timeout=200, adjust_batch=True, cost=cost)


def head_specs():
    return [{"op":op, "layer":l, "head":h} for l,h,op in product(range(16), range(10), ("head_zero","head_mean"))]


def block_specs():
    return [{"op":op, "layer":l} for l,op in product(range(16), ("block","attention","mlp","gate_mean","value_mean"))]


def pair_specs():
    ids = [(l,h) for l,h in product(range(16),range(10))]
    options = [[(a,b) for i,a in enumerate(ids) for b in ids[i+1:] if (a[0]==b[0]) == within] for within in (True,False)]
    rng = random.Random(808151)
    pairs = rng.sample(options[0],48)+rng.sample(options[1],48)
    rng.shuffle(pairs)
    return [{"op":"pair","heads":[list(a),list(b)]} for a,b in pairs]


def stratified_jobs(models, banks, reused, start_scale, end_scale, tier):
    # Interleave all 17 models and all available benchmarks before growing samples.
    for name, items in banks.items():
        cap = BENCH_LIMITS[name]
        low, high = min(len(items), cap*start_scale), min(len(items), cap*end_scale)
        selected = items[low:high]
        width = 1 if name == "wikitext" else 8 if name == "gsm8k" else 16
        for pp in chunks(selected,width):
            for key in models:
                pp2 = [r for r in pp if r["id"] not in reused.get((name,key), {})]
                if not pp2:
                    continue
                extra = {}
                if name == "gsm8k":
                    pp2 = [row | {"kind":"numeric","task":name,"gsm8k":True} for row in pp2]
                    extra = {"settings": BASELINE | {"prompt_mode":"qa","max_new_tokens":128},
                             "batch":2,"seed":42}
                if key == "final" and start_scale == 0 and name in {"arc_easy","arc_challenge","hellaswag","mmlu"}:
                    new_ids = {r["id"] for r in selected[:16]}
                    extra["parity_ids"] = [r["id"] for r in pp2 if r["id"] in new_ids]
                yield make("benchmark", "matched_benchmarks", model=key, tier=tier, timeout=180,
                           benchmark=name, item_ids=[r["id"] for r in pp2], cost=len(pp2)*(60 if name=="gsm8k" else 15 if name=="wikitext" else 3),
                           **extra)


def initial_configs(prior):
    source = prior.json("RECOMMENDED_PRESETS.json")["development_nominations"]
    anchors = [v["settings"] for v in source.values() if v.get("settings")]
    seed = BASELINE | {"output_reservation":64}
    configs = [BASELINE, *anchors]
    for mode, penalty, sampling in product(("qa","raw","few_shot"), (1.0,1.12),
                                           ({}, {"temperature":.25,"top_p":.8},
                                            {"temperature":.5,"top_k":20,"min_p":.02},
                                            {"eos_logit_bias":1.0,"no_repeat_ngram_size":3})):
        configs.append(seed | {"prompt_mode":mode,"repetition_penalty":penalty,**sampling})
    return list({stable_id(c):c for c in configs}.values())[:28]


def refine(anchors, visited):
    configs = []
    for anchor in anchors[:6]:
        for mode, bias, width, repetition in (("qa",.5,64,1.05),("few_shot",1.,128,1.12),("raw",2.,32,1.0),
                                              ("qa",-1.,96,1.2),("few_shot",0.,64,1.0),("raw",.5,128,1.12)):
            config = anchor | {"prompt_mode":mode,"eos_logit_bias":bias,"max_new_tokens":width,"repetition_penalty":repetition}
            if config.get("min_new_tokens",0) >= width:
                continue
            if stable_id(config) not in visited:
                configs.append(config)
                visited.add(stable_id(config))
    return configs


def required(models, banks, reused, configs):
    jobs = []
    jobs.extend(perturb_jobs(language_cases("causal-main",48),head_specs(),"heads"))
    jobs.extend(perturb_jobs(language_cases("blocks-main",40),block_specs(),"components"))
    jobs.extend(perturb_jobs(language_cases("pairs-main",32),pair_specs(),"head_pairs"))
    for pp in chunks(language_cases("patch-main",32),4):
        jobs.append(make("patch","activation_patching",items=pp,layers=list(range(16)),cost=5*len(pp)*16))
    for n in range(6):
        jobs.append(make("induction","induction",seeds=list(range(42000+n*24,42024+n*24)),
                         discovery=8,heads=6,cost=240,timeout=180))
    for cc in chunks(context_cases(4),8):
        jobs.append(make("context","context",items=cc,cost=sum(x["length"] for x in cc)/100,timeout=180))
    for pp in chunks(list(islice(assisted_items(500),300,420)),10):
        for seed in SEEDS[:2]:
            jobs.append(make("tools","assisted",items=pp,seed=seed,cost=len(pp)*128,timeout=180))
    jobs.extend(stratified_jobs(models,banks,reused,0,1,1))
    jobs.extend(gen_jobs(generation_cases("dev-a",96),configs,"search_dev_a",SEEDS[:2]))
    refs = ("final","s075","fcl04_a400","fcl01_arm_b_final","early_pretrain")
    for key in refs:
        for pp in chunks(language_cases("reps-main",48),12):
            for kind in ("representation","cross_cka"):
                jobs.append(make(kind,kind,model=key,items=pp,cost=len(pp)*16,timeout=160))
        for rr in chunks(list(range(16)),4):
            jobs.append(make("spectrum","spectrum",model=key,layers=rr,rank=24,repeat=0,cost=90,timeout=150))
        jobs.append(make("drift","drift",model=key,cost=100,timeout=160))
    for pp in chunks(language_cases("numeric-main",48),6):
        jobs.append(make("numerical","numerical",items=pp,cost=len(pp)*3))
    for pp in chunks(language_cases("perf-main",24),4):
        jobs.append(make("efficiency","efficiency",items=pp,cost=len(pp)*48))
    return jobs


def optional_tiles(models,banks,reused,configs):
    # Each wave brings disjoint prompts/items, longer-tail domains or an independent numerical replicate.
    for wave in range(1,CORE_EXPANSION_WAVES+1):
        jobs = []
        jobs.extend(perturb_jobs(language_cases("causal-extra",24,(wave-1)*24),head_specs(),"heads_extension",tier=4))
        jobs.extend(perturb_jobs(language_cases("blocks-extra",20,(wave-1)*20),block_specs(),"components_extension",tier=4))
        jobs.extend(perturb_jobs(language_cases("pairs-extra",24,(wave-1)*24),pair_specs(),"pairs_extension",tier=4))
        jobs.extend(stratified_jobs(models,banks,reused,wave,wave+1,4))
        for block in chunks(context_cases(2,4+(wave-1)*2),8):
            jobs.append(make("context","context_extension",items=block,tier=4,cost=sum(c["length"] for c in block)/100,timeout=180))
        candidates = configs[:12] if wave < 3 else configs[:6]
        jobs.extend(gen_jobs(generation_cases(f"extension-{wave}",160),candidates,"search_stability",SEEDS,tier=4))
        if wave <= 2:
            primary_models = {"final","s075","fcl04_a400","fcl01_arm_b_final","early_pretrain"}
            for key in models:
                for pp in chunks(language_cases(f"reps-extra-{wave}",32),8):
                    jobs.append(make("cross_cka","cross_cka_extension",model=key,items=pp,tier=4,cost=len(pp)*16))
                if wave == 1 and key not in primary_models:
                    jobs.append(make("drift","drift_extension",model=key,tier=4,cost=100,timeout=160))
                if wave == 1:
                    for rr in chunks(list(range(16)),4):
                        jobs.append(make("spectrum","spectrum_extension",model=key,tier=4,layers=rr,rank=32,
                                         repeat=1,cost=100,timeout=150))
        yield wave,jobs
    # Independent sample growth for small effects and subject-level uncertainty.
    # With short panels saturated, spend time on held-out public items available in their source split.
    for wave in range(CORE_EXPANSION_WAVES+1,OPTIONAL_WAVES+1):
        jobs = list(stratified_jobs(models,banks,reused,wave,wave+1,4))
        if jobs:
            yield wave,jobs
