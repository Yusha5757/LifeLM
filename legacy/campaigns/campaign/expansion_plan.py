"""Bounded coverage jobs after the locked confirmation phase."""
from collections import defaultdict
import random
import statistics

from .historical import additional


def suite(root, mode, projection):
    from .assisted import items
    short = mode != "production"
    historical = ["final", "base", "s075", *[r["id"] for r in additional(root)]]
    if short:
        historical = ["final"] + historical[3:4]
    tier = 1
    ladder = [{"kind":"historical_ladder","category":"historical_ladder","model":key,"short":short,"tier":tier,"timeout":180}
              for key in historical]
    reps = ["base","s075","fcl04_a240","foundation_lora","fcl01_arm_b_final"] if not short else ["base"]
    known = set(historical) | {"base","s075"}
    comparisons = [{"kind":"weight_drift","category":"weight_drift","model":"base","other":key,
                    "short":short,"tier":2,"timeout":260}
                   for key in ["final",*reps] if key in known and key != "base"]
    comparisons += [{"kind":"representation","category":"representations","model":"final","other":key,"tier":2,"timeout":150}
                    for key in reps[2:] if key in known]
    induction_models = [key for key in ("final","base","s075","fcl01_arm_b_final","fcl04_a400") if key in known]
    seeds = [101,103,107,109,113,127] if short else [101,103,107,109,113,127,131,137,139,149,151]
    causal = [{"kind":"induction","category":"induction","model":key,"induction_seeds":seeds,
               "induction_discovery":2 if short else 3,"tier":1,"timeout":180}
              for key in (induction_models[:2] if short else induction_models)]
    capacity = projection.get("tokens_per_second",0)
    count = 2 if short else min(96,max(20,int(capacity*4)))
    panel = list(items(count))
    assist = [{"kind":"assisted","category":"assisted","items":panel[i:i+6],"batch":min(4,projection.get("batch",1)),
               "output_limit":8 if short else 24,"tier":1,"timeout":150,"cost":len(panel[i:i+6])*4}
              for i in range(0,count,6)]
    contextual = {"kind":"contextual_tools","category":"contextual_tools","role":"cpu","tier":1,"timeout":45}
    return ladder, causal + assist + [contextual] + comparisons


def paired_jobs(store, short):
    values = defaultdict(list)
    for shard in store.results("interpretability"):
        for row in shard["records"]:
            if row["intervention"] == "head" and row.get("delta_nll") is not None:
                values[(row["layer"],row["head"])].append(row["delta_nll"])
    ranked = sorted(values,key=lambda h:(-abs(statistics.mean(values[h])),h))
    if len(ranked)<2:
        return []
    declared = [(ranked[0],ranked[1],"top_ranked")]
    for layer in sorted({h[0] for h in ranked[:12]}):
        layer_heads=[h for h in ranked if h[0]==layer]
        if len(layer_heads)>1:
            declared.append((layer_heads[0],layer_heads[1],"within_layer"))
    if len({h[0] for h in ranked})>1:
        declared.append((ranked[0],next(h for h in ranked if h[0]!=ranked[0][0]),"cross_layer"))
    unique = {tuple(sorted((a,b))):kind for a,b,kind in declared}
    rng = random.Random(52391)
    pair_pool = [h for h in sorted(values) if h not in ranked[:min(12,len(ranked)//2)]]
    specs = [{"heads":[a,b],"selection":kind} for (a,b),kind in list(unique.items())[:12]]
    for _ in range(1 if short else 12):
        if len(pair_pool)<2:
            break
        pair = tuple(sorted(rng.sample(pair_pool,2)))
        if pair not in unique:
            unique[pair] = "random_null"
            specs.append({"heads":list(pair),"selection":"random_null"})
    return [{"kind":"head_pairs","category":"head_interactions","cases":specs[i:i+4],"tier":3,"timeout":120}
            for i in range(0,len(specs),4)]
