"""Test the Session 2 additions while keeping upstream GPU paths unchanged."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import torch

from lifelm_campaign_v2 import data, portfolio
from lifelm_posttrain_v1.data import load_tokenizer
from . import curriculum, policy
from .campaign import compact_evidence, link_or_copy
from .confirm import select_confirmation_pairs
from .worker import summarize_new

BASELINES=[{"name":k,"length":4096 if k==policy.CONTEXT else 2048,"receipt":{"score":{}}}
           for k in (policy.CONTEXT,policy.SHORT,policy.CONSERVATIVE,"long4-retention-anchor")]

def score(new=6,long=4,n=8,delta=.04):
    return {"anchor_delta":{"math":delta},"family_counts":{"long-link":{"usable":long}},
            "new_short_usable":new,"new_short_pairs":new//2,"new_short_families":min(new,3),
            "paired_usable":6,"usable":9,"teacher_pair_both_positive":11,"long_decoded":n}

def simulate(short_only=False, fast_initial=False, promote=False):
    plan=policy.Progressive("long4-retention-anchor")
    eligible={portfolio.profile_key(t.config):not short_only or t.config["length"]<=2048 for t in policy.build()}
    active={}
    done=[]
    selected=list(BASELINES)
    horizon=portfolio.clock_budget(11,18.84,1,35)
    now=180.
    idle={0,1}
    while horizon-now>360:
        for gpu in sorted(idle):
            trial=plan.take(horizon-now,{},eligible,selected,True)
            if trial is None:
                continue
            cfg,duration,_=portfolio.fit(trial,horizon-now,{(2048,"full"):.28,(2048,"lora"):.37},8)
            if fast_initial and len(done)+len(active)<2:
                duration=900.
            active[gpu]=(now+duration,trial)
        idle={0,1}-active.keys()
        if not active:
            break
        gpu=min(active,key=lambda x:active[x][0])
        now,trial=active.pop(gpu)
        idle.add(gpu)
        done.append({"gpu":gpu,"end_s":now,"name":trial.name,"parent":trial.parent,
                     "length":trial.config["length"]})
        plan.finished.add(trial.name)
        if promote:
            selected.append({"name":trial.name,"length":trial.config["length"],"receipt":{"score":score()}})
    return {"virtual_elapsed_s":max([now,*[end for end,_ in active.values()]]),"timeline":done,
            "disabled":plan.dropped,"unused":[x.name for x in plan.waiting],"horizon_s":horizon}

class SessionTests(unittest.TestCase):
    def test_matched_data_splits_and_exact_signed_results(self):
        for serial in range(60):
            rows=curriculum.short_pair("train",serial,"signed")
            self.assertNotEqual(rows[0].answer,rows[1].answer)
            self.assertNotEqual(rows[0].key,curriculum.short_pair("confirmation",serial,"signed")[0].key)
        tok=load_tokenizer(Path("lifelm_v02_week_3/data/bpe_16k/tokenizer.json"))
        for cap in (4096,8192):
            rows=curriculum.long_pair("adaptive",30,cap,.86,True)
            enc=[data.encode(row,tok,cap) for row in rows]
            self.assertTrue(all(len(x.prompt)>cap*.70 for x in enc))
            self.assertEqual(rows[1].answer,"unknown")
            self.assertTrue(all(x.divergence is not None for x in enc))

    def test_route_prevents_base_restarts_and_reuses_progress(self):
        s=simulate(promote=True)
        pairs={row["name"]:row for row in s["timeline"]}
        self.assertEqual(pairs["skills-primary"]["parent"],"long4-retention-anchor")
        self.assertEqual(pairs["context-4k-bridge"]["parent"],policy.CONTEXT)
        self.assertEqual(pairs["context-8k-progression"]["parent"],"context-4k-bridge")
        self.assertTrue(any(row["parent"] in pairs for row in pairs.values()))
        self.assertEqual({x["gpu"] for x in s["timeline"]},{0,1})

    def test_confirmation_decodes_all_three_depths(self):
        tok=load_tokenizer(Path("lifelm_v02_week_3/data/bpe_16k/tokenizer.json"))
        rows=[data.encode(row,tok,4096) for row in curriculum.evaluation("confirmation",4096)]
        emitted=select_confirmation_pairs(rows,90)
        self.assertEqual(sum(len(row.prompt)>2048 for row in emitted),12)
        self.assertEqual(len(emitted),90)

    def test_failed_optional_and_failed_promotion_still_use_time(self):
        for kwargs in ({"short_only":True},{"fast_initial":True},{"fast_initial":True,"short_only":True}):
            s=simulate(**kwargs)
            self.assertGreaterEqual(s["virtual_elapsed_s"],35000)
            self.assertLessEqual(s["virtual_elapsed_s"],s["horizon_s"])
            if kwargs.get("short_only"):
                self.assertTrue(all(row["length"]==2048 for row in s["timeline"]))

    def test_scored_outputs_and_retention_dominate_proxy_loss(self):
        self.assertGreater(policy.quality(score(new=6)),policy.quality(score(new=7,delta=.2)))
        self.assertGreater(policy.checkpoint_quality(score(new=2,long=5)),policy.checkpoint_quality(score(new=8,long=4)))
        item={"length":8192,"receipt":{"score":score(long=1)}}
        better={"length":4096,"receipt":{"score":score(long=7)}}
        self.assertGreater(policy.context_quality(better),policy.context_quality(item))

    def test_single_generation_cannot_count_as_counterfactual_success(self):
        detail={"s2-confirmation-abc-signed-0":{"usable":True,"prompt_tokens":30,"family":"signed","expected":"4","response":"4"}}
        self.assertEqual(summarize_new({"cases_detail":detail})["new_short_pairs"],0)
        detail["s2-confirmation-abc-signed-1"]={**next(iter(detail.values())),"expected":"-4"}
        self.assertEqual(summarize_new({"cases_detail":detail})["new_short_pairs"],1)

    def test_evidence_excludes_weights_and_hardlink_survives_pruning(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            run=root/"runs/run1"
            run.mkdir(parents=True)
            p=run/"gen.pt"
            p.write_bytes(b"verified native fixture")
            candidate=root/"candidates/a"
            candidate.mkdir(parents=True)
            native=candidate/"native.pt"
            link_or_copy(p,native)
            p.unlink()
            self.assertEqual(native.read_bytes(),b"verified native fixture")
            (run/"generations.jsonl").write_text('{"response":"usable"}\n')
            (candidate/"publication.json").write_text('{"matched":true}')
            (root/"session_report.json").write_text('{"status":"SUCCESS"}')
            archive=compact_evidence(root)
            with ZipFile(archive) as z:
                self.assertEqual(set(z.namelist()),{"session_report.json","runs/run1/generations.jsonl","candidates/a/publication.json"})

if __name__=="__main__":
    unittest.main()
