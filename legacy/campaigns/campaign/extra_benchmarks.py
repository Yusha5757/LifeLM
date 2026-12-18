"""Publisher split normalizers and a local-only path for restricted benchmark assets."""
import json
from pathlib import Path
import random
import re
import zipfile

from .assets import sha
from .store import atomic, json_bytes, write_json


def prepare(source, out):
    import pyarrow.parquet as pq
    out.mkdir(parents=True,exist_ok=True)

    def emit(name, path, rows, *, split, license, url, authors, protocol, license_path=None):
        data = out / f"{name}.jsonl"
        atomic(data,b"".join(json_bytes(row) for row in rows))
        write_json(out/f"{name}.json",{"split":split,"license":license,"source":url,"authors":authors,
                  "source_sha256":sha(path),"revision":"sha256:"+sha(path),"sha256":sha(data),"protocol":protocol})
        if license_path:
            atomic(out/f"{name}.LICENSE.txt",license_path.read_bytes())

    def common(i, prompt, options, label):
        return {"id":str(i),"prompt":prompt,"options":[" "+x.strip() for x in options],"answer":label}

    p=source/"sciq"
    if p.is_file():
        rows=[]
        for i,d in enumerate(pq.read_table(p).to_pylist()):
            options=[d[k] for k in ("distractor1","distractor2","distractor3","correct_answer")]
            rows.append(common(i,d["support"].strip()+"\nQuestion: "+d["question"]+"\nAnswer:",options,3))
        emit("sciq",p,rows,split="test",license="CC-BY-NC-3.0",
             url="https://huggingface.co/datasets/allenai/sciq",authors="Johannes Welbl, Nelson F. Liu, Matt Gardner",
             protocol="SciQ test, support paragraph then zero-shot conditional option likelihood. Noncommercial private research.")
    p=source/"wino"
    if p.is_file():
        rows=[]
        with zipfile.ZipFile(p) as z:
            with z.open("winogrande_1.1/dev.jsonl") as f:
                for line in f:
                    d=json.loads(line)
                    left,right=d["sentence"].split("_",1)
                    rows.append(common(d["qID"],left.rstrip(),[d["option1"]+right,d["option2"]+right],int(d["answer"])-1))
        emit("winogrande",p,rows,split="validation",license="Apache-2.0",url="https://github.com/allenai/winogrande",
             authors="Keisuke Sakaguchi and collaborators",protocol="WinoGrande 1.1 development set; fixed prefix before blank, choice plus remainder continuation.",
             license_path=source/"wino_license")
    p=source/"truthfulqa"
    if p.is_file():
        rows=[]
        for i,d in enumerate(json.loads(p.read_bytes())):
            options=list(d["mc1_targets"])
            # Keep publisher MC1 labels; bijective dedup-free deterministic shuffle.
            gold=next(option for option,y in d["mc1_targets"].items() if y==1)
            if sum(d["mc1_targets"].values())!=1:
                raise ValueError("Unexpected TruthfulQA MC1 target count")
            random.Random(3157+i).shuffle(options)
            rows.append(common(i,"Q: "+d["question"]+"\nA:",options,options.index(gold)))
        emit("truthfulqa_mc",p,rows,split="validation",license="Apache-2.0",
             url="https://github.com/sylinrl/TruthfulQA/blob/main/data/mc_task.json",authors="Stephanie Lin, Jacob Hilton, Owain Evans",
             protocol="TruthfulQA GitHub MC1 release (790 rows), custom zero-shot Q/A likelihood; distinct from harness few-shot and HF versions.",
             license_path=source/"truthfulqa_license")
    p=source/"boolq_zip"
    q=source/"boolq_parquet"
    if p.is_file() and not zipfile.is_zipfile(p):
        p=q
    if p.is_file() or q.is_file():
        if p.is_file() and zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as z:
                member=next(n for n in z.namelist() if n.endswith("/val.jsonl"))
                data=[json.loads(line) for line in z.open(member)]
        else:
            p=q
            data=pq.read_table(p).to_pylist()
        rows=[]
        for i,d in enumerate(data):
            answer=d.get("label",d.get("answer"))
            if type(answer) not in {bool,int} or answer not in {0,1}:
                raise ValueError("Expected binary BoolQ label")
            question=d["question"].rstrip("?")+"?"
            rows.append(common(i,d["passage"]+"\nQuestion: "+question+"\nAnswer:",["no","yes"],int(answer)))
        emit("boolq",p,rows,split="validation",license="CC-BY-SA-3.0",
             url="https://huggingface.co/datasets/google/boolq",authors="Christopher Clark and collaborators, Wikipedia contributors",
             protocol="BoolQ gold validation, passage plus question and zero-shot yes/no continuation. CC BY-SA applies to transformed data.")
    p=source/"hellaswag_parquet"
    if p.is_file():
        cleanup=lambda s: re.sub(r" +"," ",re.sub(r"\[.*?\]","",s.strip().replace(" [title] ",". ")))
        rows=[]
        for i,d in enumerate(pq.read_table(p).to_pylist()):
            prompt=cleanup(d["activity_label"]+": "+d["ctx_a"]+" "+d["ctx_b"].capitalize())
            rows.append(common(i,prompt,[cleanup(x) for x in d["endings"]],int(d["label"])))
        emit("hellaswag",p,rows,split="validation",license="MIT per dataset card",url="https://huggingface.co/datasets/Rowan/hellaswag",
             authors="Rowan Zellers and collaborators",protocol="HellaSwag full official validation release; normalized ending likelihood.")
    mmlu = [(subject, source / f"mmlu_{subject}") for subject in ("machine_learning","college_mathematics","high_school_mathematics")]
    if all(path.is_file() for subject,path in mmlu):
        rows=[]
        for subject,path in mmlu:
            for i,d in enumerate(pq.read_table(path).to_pylist()):
                prefix="The following are multiple choice questions about "+subject.replace("_"," ")+".\n\n"
                prefix+=d["question"]+"\n"+"\n".join(f"{key}. {value}" for key,value in zip("ABCD",d["choices"]))+"\nAnswer:"
                rows.append(common(f"{subject}-{i}",prefix,list("ABCD"),int(d["answer"])) | {"subject":subject})
        p=mmlu[0][1]
        emit("mmlu",p,rows,split="test",license="MIT",url="https://huggingface.co/datasets/cais/mmlu",
             authors="Dan Hendrycks and collaborators",protocol="Three official MMLU test subjects; custom zero-shot choice letter likelihood.",
             license_path=source/"mmlu_license")
        receipt=json.loads((out/"mmlu.json").read_text()); receipt["subject_source_hashes"]={s:sha(p) for s,p in mmlu}
        write_json(out/"mmlu.json",receipt)
    for name,config in (("arc_easy","ARC-Easy"),("arc_challenge","ARC-Challenge")):
        p=source/f"{name}_publisher"
        if p.is_file():
            rows=[]
            for i,d in enumerate(pq.read_table(p).to_pylist()):
                rows.append(common(d["id"],"Question: "+d["question"]+"\nAnswer:",d["choices"]["text"],
                                   d["choices"]["label"].index(d["answerKey"])))
            emit(name,p,rows,split="test",license="CC-BY-SA-4.0 (current Ai2 release)",
                 url=f"https://huggingface.co/datasets/allenai/ai2_arc/tree/main/{config}",
                 authors="Peter Clark and collaborators, Allen Institute for AI",
                 protocol="Ai2 Publisher Parquet test split; raw and length-normalized option scoring.")


def local_benchmark(assets, directory, out, limit=None):
    import importlib.util
    import time
    import torch
    from lifelm_v02_week_3.inference.candidates import score_token_ids
    from .assets import load
    from .benchmarks import evaluate, provisioned
    from .metrics import prefix_tokens
    from .store import Store, job_id

    if directory is None:
        raise ValueError("Specify an independently provisioned benchmark directory")
    torch.set_num_threads(4)
    store=Store(out,reserve=64*1024**2)
    model,tok=load(assets,"final")
    bench=provisioned(directory)
    options_count,max_error=0,0.
    from collections import Counter
    observed=Counter()
    with torch.inference_mode():
        for name,info in bench.items():
            if info["status"]!="available" or info["method"]=="generation":
                continue
            items=info["items"][:limit] if limit else info["items"]
            for i in range(0,len(items),10):
                block=items[i:i+10]
                job={"kind":"benchmark_local","category":"benchmark_local","benchmark":name,
                     "receipt":info["receipt"]["sha256"],"item_ids":[d["id"] for d in block]}
                job["id"]=job_id(job)
                if job["id"] in store.index:
                    continue
                rows=[]
                for item in block:
                    try:
                        result=evaluate(model,tok,item,name)
                        row={"item_id":item["id"],"status":"scored","result":result}
                        if name.startswith("arc_"):
                            differences=[]
                            for opt,actual in zip(item["options"],result["options"]):
                                p,c=prefix_tokens(tok,item["prompt"],opt)
                                expected=score_token_ids(model,p,c)["total_log_probability"]
                                differences.append(abs(expected-actual["sum_logp"]))
                            row["backend_parity_errors"]=differences
                        rows.append(row)
                    except ValueError as exc:
                        rows.append({"item_id":item["id"],"status":"unscored","reason":str(exc)})
                store.commit(job,rows,{"local_only":bool(info["receipt"].get("local_only"))})
        for body in store.results("benchmark_local"):
            for row in body["records"]:
                observed[f'{body["job"]["benchmark"]}:{row["status"]}']+=1
                delta=row.get("backend_parity_errors",[])
                options_count+=len(delta)
                max_error=max(max_error,*delta) if delta else max_error
    store.snapshot()
    write_json(store.root/"BENCHMARK_LOCAL_SUMMARY.json",{"items":dict(observed),"option_comparisons":options_count,
               "max_absolute_log_likelihood_difference":max_error,
               "harness_available":importlib.util.find_spec("lm_eval") is not None,
               "oracle":"Existing LifeLM deployment score_token_ids",
               "protocol_note":"Reference parity compares aligned likelihood arithmetic; external harness evaluation is a distinct check."})


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    prepare(args.source,args.output)
