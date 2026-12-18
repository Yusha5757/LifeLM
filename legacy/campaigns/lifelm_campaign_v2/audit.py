"""Local V2 source, data, protection and downloaded-evidence audit."""

import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics

from lifelm_posttrain_v1.data import load_tokenizer,read_rows
from lifelm_v02_week_3.inference.load_model import TOKENIZER_SHA256, file_sha256, verify_sha256
from . import data

ROOT=Path(__file__).resolve().parents[1]
V1=ROOT/"artifacts_v02/autonomous_campaign_v1_20261210"
V1_MANIFEST="574ef096a04434e974fa6be0c98d4015d58814a5b792df8d7b8b9aa7ad6d8147"
OLD=ROOT/"artifacts_v02/posttrain_v1_20261210"
HISTORY=ROOT/"LIFE_LM_SFT/AUTONOMOUS_SESSION_1"
PRIVATE=re.compile(r"(?i)\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b|(?:AKIA|ASIA)[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9_]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{25,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|/home/[^/\s]+/|(?:https?|ftp)://[^\s/:@]+:[^\s/@]+@|(?<!\w)(?:\(\d{3}\)|\d{3})[- .]\d{3}[- .]\d{4}(?!\w)")


def write(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


def text_key(q):
    return " ".join(re.findall(r"\w+",q.casefold()))


def trigram(q):
    words=text_key(q).split()
    return set(zip(words,words[1:],words[2:]))


def historical():
    session=json.loads((HISTORY/"session_report.txt").read_text())
    confirmation=json.loads((HISTORY/"confirmation.txt").read_text())["results"]
    decisions=[json.loads(x) for x in (HISTORY/"decisions.txt").read_text().splitlines() if x]
    machine={}
    lines=list(csv.reader((HISTORY/"gpu_telemetry.txt").open()))
    for row in lines[1:]:
        gpu=row[1].strip()
        gpu_u=int(row[3].strip().split()[0])
        gpu_m=int(row[4].strip().split()[0])
        machine.setdefault(gpu,[]).append((gpu_u,gpu_m))
    outputs={}
    for name,result in confirmation.items():
        errors={}
        for pattern in ("eval-English","eval-conversation","eval-json","eval-ground-sensor"):
            samples=[x for x in result["samples"] if pattern in x["id"]]
            count=Counter(re.sub(r"\s+"," ",item["response"].strip()) for item in samples)
            errors[pattern]={"cases":len(samples),"common_outputs":count.most_common(2)}
        outputs[name]={**{k:result[k] for k in ("strict","cases","answer_nll","eos_nll","stops","answerability","proxy_deltas")},
                       "examples":errors}
    return {"file_identities":{p.name:file_sha256(p) for p in sorted(HISTORY.glob("*.txt"))},
            "wall_s":session["elapsed_wall_seconds"],"training_budget_s":session["budget_seconds"],
            "internal_budget_used":session["elapsed_wall_seconds"]/session["budget_seconds"],
            "status":session["status"],"recovery":session["recovery"],"arms":session["arms"],
            "experimental_updates":sum(x["applied_updates"] for x in session["arms"] if x["arm"]["stage"]!="preflight"),
            "last_decisions":decisions[-5:],"confirmation":outputs,
            "utilization":{k:{"mean":statistics.mean(t[0] for t in v),"median":statistics.median(t[0] for t in v),
                              "zero":sum(t[0]==0 for t in v),"n":len(v),"peak_mem_mib":max(t[1] for t in v)} for k,v in machine.items()},
            "long_context":{n:json.loads((HISTORY/f"context-{n}.txt").read_text()) for n in (4096,8192)},
            "sdpa":{n:json.loads((HISTORY/f"sdpa-cuda-{n}.txt").read_text()) for n in (0,1)},
            "additional_committed_outputs":"No authenticated Kaggle CLI, plug-in or browser session available."}


def protection():
    previous=json.loads((OLD/"receipts/protected_assets.json").read_text())
    for name,h in previous["inputs"].items():
        verify_sha256(Path(name),h)
    frozen=ROOT/"artifacts_v02/phase95_sft_512_kaggle_v2_evaluation_20261210"
    for name,h in previous["previous_report_artifacts"].items():
        verify_sha256(frozen/name,h)
    old_v1=json.loads((V1/"kaggle/release_receipt.json").read_text())
    verify_sha256(V1/"kaggle/LifeLM_v02_Autonomous_Campaign_v1_Private.zip",old_v1["archive_sha256"])
    verify_sha256(V1/"kaggle/LifeLM_v02_Autonomous_Session_1.ipynb",old_v1["notebook_sha256"])
    return {"old_protected_references":len(previous["inputs"])+len(previous["previous_report_artifacts"]),
            "v1_archive_sha256":old_v1["archive_sha256"],"v1_notebook_sha256":old_v1["notebook_sha256"]}


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    write(out/"v1_evidence.json",historical())
    write(out/"protected.json",protection())
    manifest=V1/"data/manifest.json"
    verify_sha256(manifest,V1_MANIFEST)
    sources=json.loads(manifest.read_text())
    legacy=V1/"data/campaign.jsonl"
    pin=sources["files"][legacy.name]["sha256"]
    verify_sha256(legacy,pin)
    old=read_rows(legacy)
    tok=load_tokenizer(ROOT/"lifelm_v02_week_3/data/bpe_16k/tokenizer.json")
    exclusions=[]
    cleared=[]
    for row in old:
        if row["split"]!="train":
            raise ValueError("Unexpected held-out legacy record")
        if PRIVATE.search(json.dumps(row,ensure_ascii=False)):
            exclusions.append(row["id"])
        else:
            cleared.append(row)
    destination=out.parent/"data/authored_legacy.jsonl"
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("w",encoding="utf-8") as stream:
        for row in cleared:
            stream.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
    for row in cleared:
        data.encode(data.from_legacy(row),tok,2048)
    protected=[]
    reg=json.loads((ROOT/"artifacts_v02/phase95_step1_preparation_20261206_203831/family_registry.json").read_text())
    protected.extend(r["question"] for r in read_rows(ROOT/reg["source"]))
    prior=[V1/"data"/n for n in ("monitor.jsonl","confirmation.jsonl")]
    for path in prior:
        verify_sha256(path,sources["files"][path.name]["sha256"])
        protected.extend(r["question"] for r in read_rows(path))
    protected_keys={text_key(x) for x in protected}
    signatures=[trigram(x) for x in protected]
    questions=Counter()
    pairs=Counter()
    answer_counts=defaultdict(Counter)
    privacy_scan=0
    near=[]
    collisions=[]
    lengths=defaultdict(list)
    for mix in data.MIX:
        for step in range(48):
            batch=list(data.cases("train",mix,step,32,9513+rng_for(mix),2048,ramp=25))
            for x,y in zip(batch[::2],batch[1::2],strict=True):
                if x.expected!=y.expected:
                    pairs["different_answers"]+=1
                else:
                    pairs["same_answer_ce_only"]+=1
                for example in (x,y):
                    enc=data.encode(example,tok,2048)
                    lengths["train_short"].append(len(enc.prompt)+len(enc.answer))
                    value=text_key(example.question)
                    if value in protected_keys:
                        collisions.append(example.key)
                    if example.category not in ("conversation","grounded"):
                        sig=trigram(example.question)
                        if sig:
                            mx=max(len(sig & z)/len(sig | z) for z in signatures)
                            if mx>=.70:
                                near.append((example.key,mx))
                    questions[example.family]+=1
                    answer_counts[example.family][example.expected]+=1
                    privacy_scan+=bool(PRIVATE.search(" ".join((example.question,example.answer,*example.evidence))))
                    if enc.answer[0]==0 or not enc.answer:
                        raise ValueError("Invalid answer target stream")
    fingerprints={}
    for length in (4096,8192):
        for split in ("train","adaptive","confirmation"):
            for serial in range(75):
                for x in data.long_pair(split,serial,length):
                    enc=data.encode(x,tok,length)
                    lengths[f"{split}_{length}"].append(len(enc.prompt))
                    privacy_scan+=bool(PRIVATE.search(" ".join((x.question,x.answer,*x.evidence))))
    held={}
    for split in ("adaptive","confirmation"):
        panel=list(data.evaluation(split,2048))
        held[split]=len(panel)
        fingerprints[split]=hashlib.sha256(repr(panel).encode()).hexdigest()
        if any(text_key(x.question) in protected_keys and not x.history for x in panel):
            raise ValueError("New panel reproduces an earlier prompt")
        for x in panel:
            data.encode(x,tok,2048)
            privacy_scan+=bool(PRIVATE.search(repr(x)))
        for length in (4096,8192):
            for x in data.evaluation(split,length):
                if x.family.startswith("long"):
                    data.encode(x,tok,length)
                    privacy_scan+=bool(PRIVATE.search(repr(x)))
    for split in ("train","heldout"):
        for _,rows in data.anchors(split,tok):
            for ids in rows:
                privacy_scan+=bool(PRIVATE.search(tok.decode(ids)))
    if collisions or privacy_scan:
        raise ValueError(f"Privacy/overlap scan failed: {len(collisions)} old question matches, {privacy_scan} privacy matches")
    if near:
        raise ValueError(f"Potential near-overlap with previously inspected panels: {near[:10]}")
    max_share={key:max(counts.values())/sum(counts.values()) for key,counts in answer_counts.items()}
    record={"version":data.VERSION,"tokenizer_sha256":TOKENIZER_SHA256,
            "verified_reused_authored_rows":len(cleared),"all_legacy_tokenized":True,"legacy_sha256":file_sha256(destination),
            "prior_legacy_source_sha256":pin,"legacy_rows_quarantined":exclusions,"runtime_generator":True,
            "generator_sha256":file_sha256(Path(data.__file__)),"old_panel_questions_scanned":len(protected),
            "train_examples_audited":sum(questions.values()),"training_case_counts":dict(questions),
            "audit_length_ranges":{k:[min(v),statistics.median(v),max(v)] for k,v in lengths.items()},
            "moderate_short_answer_modal_share":max_share,"pairs":dict(pairs),"monitor_cases":held,
            "monitor_fingerprints":fingerprints,"exact_collisions":len(collisions),"near_overlap":len(near),
            "pattern_hits":privacy_scan,"held_out_bridge_families":data.BRIDGE,
            "only_original_project_material":True,"sealed_test_accessed":False,"raw_corpus_included":False,
            "monitor_distribution":"Fresh entities and prompt wording; six withheld operator compositions",
            "coverage_limitation":"Audits use deterministic stream samples, not an exhaustive claim over all possible seeds."}
    write(out/"data_audit.json",record)
    print(json.dumps({k:record[k] for k in ("train_examples_audited","pairs","monitor_cases","exact_collisions",
                                           "near_overlap","pattern_hits","audit_length_ranges")},indent=2))


def rng_for(mix):
    return data.seed_for("local audit",mix)%2**31


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
