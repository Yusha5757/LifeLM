"""Autonomous timed two-GPU campaign with recoverable workers and transactional promotion."""

import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time

import torch

from lifelm_posttrain_v1 import checkpoint
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, file_sha256, verify_sha256
from . import evaluation, portfolio, train

ROOT=Path(__file__).resolve().parents[1]
OUTPUT_LIMIT=17_500_000_000
WORKER_RESERVE=4_800_000_000


def read(path):
    return json.loads(path.read_text())


def disk_bytes(root):
    length=0
    for path in root.rglob("*"):
        try:
            length += path.stat().st_size if path.is_file() else 0
        except FileNotFoundError:
            continue
    return length


def jsonl(path):
    if not path.is_file():
        return []
    # The last record can be in flight while a worker is still writing.
    rows=[]
    for row in path.read_text(errors="replace").splitlines():
        try:
            rows.append(json.loads(row))
        except ValueError:
            break
    return rows


def reason(path):
    if not path.exists():
        return "unexpected"
    lines=path.read_text(errors="replace")[-100000:].strip().splitlines()
    terminal=lines[-1].casefold() if lines else ""
    if any(x in terminal for x in ("sha-256 mismatch","misses its verified","boundary escapes","dataset integrity")):
        return "integrity"
    if "evaluationfailure: evaluation sdpa unavailable" in terminal:
        return "evaluation_attention"
    if "evaluationfailure:" in terminal or "kv cache dtype mismatch" in terminal:
        return "evaluation"
    if any(x in terminal for x in ("out of memory","outofmemoryerror","memoryerror","insufficient memory","gpu headroom")):
        return "oom"
    if any(x in terminal for x in ("has fallen off","device is lost","device is busy","cuda-capable device is busy or unavailable")):
        return "device"
    if any(x in terminal for x in ("no available kernel","no viable backend","no suitable kernel",
                                  "no operator found for memory_efficient_attention")):
        return "attention"
    if any(x in terminal for x in ("nonfinite","ineffective amp")):
        return "numerical"
    if "causal" in terminal or "bpe" in terminal:
        return "data"
    return "unexpected"


def check_preflight_updates(rows, measured, proof):
    applied=[x for x in rows if x["event"]=="update" and x.get("applied") is True]
    memory=measured["memory"]
    fields=("grad_norm","sft","contrast","kl","anchor_ce","lr","amp_scale","seconds")
    if (not rows or rows[-1]["event"]!="end" or measured["precision"]!="fp16"
            or measured["successful"]<3 or len(applied)!=measured["successful"]
            or proof["successful"]!=measured["successful"]
            or any(not all(math.isfinite(row[key]) for key in fields)
                   or row["seconds"]<=0 or row["amp_scale"]<=0 for row in applied)
            or not 0<memory["peak_allocated"]<=memory["peak_reserved"]<=memory["capacity"]
            or not 0<memory["free_before"]<=memory["capacity"]
            or memory["headroom"]!=memory["free_before"]-memory["peak_reserved"]
            or memory["headroom"]<max(2*1024**3,.15*memory["capacity"])):
        raise ValueError("Incomplete materialized FP16 preflight")


def check_preflight_evaluation(measured, proof):
    score=proof.get("score") or {}
    reload=measured.get("verified_export") or {}
    probe=score.get("decode_probe") or {}
    native=reload.get("native_probe") or {}
    modes=("cached_fp32","uncached_fp32")
    long_profile=proof["identity"]["config"]["length"]>2048
    if (score.get("evaluation_precision")!="fp32" or score.get("decoded",0)<4
            or not math.isfinite(score.get("answer_nll",float("nan")))
            or reload.get("boundary")!=proof["boundary"]
            or any(x.get("forwards")!=3 or x.get("mode") not in modes
                   or not math.isfinite(x.get("max_abs_difference",float("nan"))) for x in (probe,native))
            or (long_profile and (probe.get("prompt_tokens",0)<=2048 or score.get("long_decoded",0)<2
                                  or measured["exposure"]["long_examples"]<3))):
        raise ValueError("Incomplete generation, scoring or native reload preflight")


class Campaign:
    def __init__(self,args):
        self.args=args
        self.out=args.out
        self.out.mkdir(parents=True,exist_ok=False)
        self.runs=self.out/"runs"
        self.candidates=self.out/"candidates"
        self.runs.mkdir()
        self.candidates.mkdir()
        self.begin=time.monotonic()
        self.budget=portfolio.clock_budget(args.hours,args.quota,args.charge,args.setup)
        self.end=self.begin+self.budget
        self.portfolio=portfolio.Portfolio()
        self.profile={}
        self.profiles_ok={"short":False}
        self.micro={"full":8,"lora":8}
        self.active={}
        self.candidate=[]
        self.previous={}
        self.history=[]
        self.preflight={}
        self.errors=[]
        self.cooldown={}
        self.retry=[]
        self.stopped=False
        self.gpus=[]
        self.recovery_events=[]
        self.unscored_recovery=None
        self.production_started=False
        self.paths={}
        self.status="FAILURE"
        self.exit_reason="required startup gate"

    def note(self,event,**details):
        record={"event":event,"elapsed_s":round(time.monotonic()-self.begin,2),
                "remaining_s":round(max(0,self.end-time.monotonic()),2),**details}
        with (self.out/"decisions.jsonl").open("a") as stream:
            stream.write(json.dumps(record,allow_nan=False)+"\n")
        print(json.dumps(record,ensure_ascii=False,allow_nan=False),flush=True)

    def remaining(self):
        return self.end-time.monotonic()

    def available_disk(self):
        return min(OUTPUT_LIMIT-disk_bytes(self.out),shutil.disk_usage(self.out).free-950_000_000)

    def initialise(self):
        verify_sha256(self.args.base,CHECKPOINT_SHA256)
        if self.args.legacy:
            if not self.args.legacy_sha256:
                raise ValueError("Instruction mixture requires its pinned digest")
            verify_sha256(self.args.legacy,self.args.legacy_sha256)
        count=torch.cuda.device_count()
        if count!=2:
            raise RuntimeError(f"Required dual-device CUDA environment has {count} device(s)")
        self.gpus=list(range(count))
        hardware={i:{"name":torch.cuda.get_device_name(i),"capability":torch.cuda.get_device_capability(i),
                     "memory_bytes":torch.cuda.get_device_properties(i).total_memory} for i in self.gpus}
        if self.args.prior:
            report_path=self.args.prior/"session_report.json"
            if not self.args.prior_sha256:
                raise ValueError("Prior committed output requires the original session report digest")
            verify_sha256(report_path,self.args.prior_sha256)
            report=read(report_path)
            for item in report["candidates"]:
                root=(self.args.prior/item["relative_dir"]).resolve()
                if not root.is_relative_to(self.args.prior.resolve()):
                    raise ValueError("Prior committed candidate escaped its mount")
                receipt=read(root/"publication.json")
                pair=receipt["record"]
                if pair!=item["receipt"] or receipt.get("matching_boundary") is not True:
                    raise ValueError("Prior candidate differs from the pinned session report")
                verify_sha256(root/"native.pt",pair["native_sha256"])
                verify_sha256(root/"recovery.pt",pair["recovery_sha256"])
                self.previous[item["name"]]={**item,"native":str(root/"native.pt"),"receipt":pair}
        self.note("verified_environment",hardware=hardware,torch=str(torch.__version__),cuda=torch.version.cuda,
                  cudnn=torch.backends.cudnn.version(),maximum_wall_hours=self.args.hours,
                  quota_hours=self.args.quota,billing_factor=self.args.charge,usable_seconds=self.budget,
                  prior=list(self.previous))

    def launch(self,trial,gpu,config,seconds,preflight=False,existing=None,start=None,applied_limit=0):
        if not preflight and self.remaining()<160:
            raise RuntimeError("Insufficient time to launch")
        if existing:
            job=existing
            directory=job["directory"]
            label=job["label"]
        else:
            label=trial.name
            directory=self.runs/label
            cfg=self.runs/(label+".config.json")
            checkpoint.atomic_json(cfg,config)
            job={"trial":trial,"directory":directory,"config":config,"cfg":cfg,
                 "stdout":self.runs/(label+".stdout.log"),"label":label,"start":start,
                 "attempted_resume":False,"preflight":preflight}
        command=[sys.executable,"-B","-m","lifelm_campaign_v2.train",
                 "--base",str(self.args.base),"--tokenizer",str(self.args.tokenizer),
                 "--device",f"cuda:{gpu}","--config",str(job["cfg"]),"--out",str(directory),
                 "--seconds",str(max(120,seconds)),"--threads","2"]
        if self.args.legacy and not preflight:
            command+=["--legacy",str(self.args.legacy)]
        if start:
            command+=["--start",start["native"],"--start-sha256",start["receipt"]["native_sha256"]]
        if preflight:
            command+=["--preflight","--applied-limit",str(applied_limit)]
        if existing:
            command+=["--resume"]
        with job["stdout"].open("a") as stream:
            process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        job.update(process=process,gpu=gpu,begin=time.monotonic(),wall=seconds,stopping=None,reported=0)
        self.active[gpu]=job
        self.note("launched",name=label,gpu=gpu,preflight=preflight,seconds=seconds,config=config,
                  reason=trial.rationale,resume=bool(existing),parent=start["name"] if start else None)
        if not preflight and not self.production_started:
            self.production_started=True
            started={"name":label,"gpu":gpu,"remaining_training_seconds":max(0,self.remaining())}
            checkpoint.atomic_json(self.out/"production_started.json",started)
            self.note("PRODUCTION TRAINING STARTED",**started)

    def stop(self,job,cause):
        if job.get("stopping") is None and job["process"].poll() is None:
            job["stopping"]=(cause,time.monotonic())
            job["process"].terminate()
            self.note("stop_request",name=job["label"],reason=cause)

    def wait_profile(self, pending):
        results={}
        while self.active:
            for gpu,job in list(self.active.items()):
                proc=job["process"]
                code=proc.poll()
                if code is None:
                    if time.monotonic()-job["begin"]>job["wall"]+30 or self.remaining()<105 or self.stopped:
                        self.stop(job,"preflight elapsed deadline")
                    if job["stopping"] and time.monotonic()-job["stopping"][1]>45:
                        proc.kill()
                    continue
                del self.active[gpu]
                result={"status":"FAIL","exit":code,"reason":reason(job["stdout"]),"name":job["label"]}
                if code==0:
                    try:
                        proof=read(job["directory"]/"latest.json")
                        train.validate_pair(job["directory"],proof,compare=True)
                        measured=read(job["directory"]/"summary.json")
                        check_preflight_updates(jsonl(job["directory"]/"metrics.jsonl"),measured,proof)
                        check_preflight_evaluation(measured,proof)
                        result={**measured,"name":job["label"],"digest_boundary":proof["boundary"],
                                "native_sha256":proof["native_sha256"],"recovery_sha256":proof["recovery_sha256"]}
                    except (OSError,KeyError,RuntimeError,TypeError,ValueError) as exc:
                        result={**result,"reason":str(exc)}
                self.preflight[job["label"]]=result
                results[gpu]=result
                self.remove_worker_boundaries(job)
                self.note("preflight_result",gpu=gpu,result=result)
            if self.active:
                time.sleep(2)
        return [results[i] for i in pending]

    def run_preflight(self):
        def run_profiles(rows):
            if self.stopped or self.remaining()<180:
                raise RuntimeError("Insufficient remaining time for a complete preflight")
            for gpu,mode,length,rope,micro in rows:
                long=length>2048
                label=f"long-{length}-{mode}-{rope}" if long else f"short-{mode}-m{micro}"
                trial=portfolio.Trial(label,4,{},"End-to-end FP16 training and FP32 scoring with native reload",0)
                cfg=asdict(train.Config(label,mode=mode,length=length,rope=rope,micro=micro,batch=4 if long else 32,
                                       mix="grounding" if long else "balanced",steps=6,interval=100,
                                       pair=.20 if long else .18,anchor=.35,replay_ce=.08,
                                       evaluation_rows=4,legacy_percent=0))
                self.launch(trial,gpu,cfg,320 if long else 260,True,applied_limit=3 if long else 4)
            if rows:
                self.wait_profile([row[0] for row in rows])
            if any(row.get("reason") in ("integrity","data") for row in self.preflight.values()):
                raise RuntimeError("Integrity or dataset failure during GPU preflight")

        modes=("full","lora")
        candidates={mode:[] for mode in modes}
        run_profiles([(gpu,mode,2048,"pi",8) for gpu,mode in enumerate(modes)])
        for gpu,mode in enumerate(modes):
            initial=self.preflight[f"short-{mode}-m8"]
            if initial["status"]=="PASS":
                candidates[mode].append((initial["median_update_s"],8))

        # Grow a passing profile, shrink only for memory or device availability.
        follow=[]
        for gpu,mode in enumerate(modes):
            initial=self.preflight[f"short-{mode}-m8"]
            if initial["status"]=="PASS":
                follow.append((gpu,mode,2048,"pi",16))
            elif initial["reason"] in ("oom","device"):
                follow.append((gpu,mode,2048,"pi",4))
        run_profiles(follow)
        for _,mode,_,_,micro in follow:
            receipt=self.preflight[f"short-{mode}-m{micro}"]
            if receipt["status"]=="PASS":
                candidates[mode].append((receipt["median_update_s"],micro))
        missing=[mode for mode in modes if not candidates[mode]]
        if missing:
            raise RuntimeError(f"Required training/evaluation path failed preflight: {', '.join(missing)}")
        for mode in modes:
            self.profile[(2048,mode)],self.micro[mode]=min(candidates[mode])
        self.profiles_ok["short"]=True

        # Verify each deployed length, parameterization and positional profile independently.
        for wave in (((0,"full",4096,"pi",1),(1,"full",8192,"pi",1)),
                     ((0,"full",4096,"ramp",1),(1,"lora",8192,"pi",1)),
                     ((0,"lora",4096,"pi",1),)):
            run_profiles(wave)
            for _,mode,length,rope,_ in wave:
                item=self.preflight[f"long-{length}-{mode}-{rope}"]
                self.profiles_ok[f"{length}-{mode}-{rope}"]=item["status"]=="PASS"
                if item["status"]=="PASS":
                    self.profile.setdefault((length,mode),item["median_update_s"])
        checkpoint.atomic_json(self.out/"preflight_status.json",{"status":"PASS","required_short":True,
                               "profiles":self.profiles_ok,"arms":self.preflight,
                               "estimated_update_s":{f"{n}-{m}":v for (n,m),v in self.profile.items()},
                               "microbatch_by_mode":self.micro})
        self.note("PREFLIGHT PASS",profiles=self.profiles_ok,short_microbatch=self.micro)

    def remove_worker_boundaries(self, job):
        for pattern in ("boundary-*",".boundary-*"):
            for path in job["directory"].glob(pattern):
                if path.is_dir():
                    shutil.rmtree(path)

    def same_boundary(self, job, pointer):
        record=read(job["directory"]/pointer)
        folder=train.validate_pair(job["directory"],record,compare=True)
        return record,folder

    def preserve(self,job):
        path=job["directory"]/"best.json"
        if not path.is_file():
            return None
        record,folder=self.same_boundary(job,"best.json")
        score=record["score"]
        if not score:
            return None
        length=job["config"].get("length",2048)
        name=job["label"]
        item={"name":name,"length":length,"receipt":record,"relative_dir":"candidates/"+name,
              "parent":job["trial"].parent}
        proposed=[x for x in self.candidate if x["name"]!=name]+[item]
        short=[x for x in proposed if x["length"]==2048]
        long=[x for x in proposed if x["length"]>2048]
        score_key=lambda x:(evaluation.strength(x["receipt"]["score"]),-max(x["receipt"]["score"]["anchor_delta"].values()))
        retained=sorted(short,key=score_key,reverse=True)[:1]
        if short:
            safest=min(short,key=lambda x:(max(x["receipt"]["score"]["anchor_delta"].values()),
                                           -x["receipt"]["score"]["usable"]))
            if safest not in retained:
                retained.append(safest)
        if long:
            # Prioritize generation on actual extended cases for long-mode promotion.
            retained.append(max(long,key=lambda x:(x["receipt"]["score"]["family_counts"].get("long-link",{}).get("usable",0)
                                                   +x["receipt"]["score"]["family_counts"].get("long-select",{}).get("usable",0),
                                                   score_key(x),x["length"])))
        if item not in retained:
            return None
        target=self.candidates/name
        with tempfile.TemporaryDirectory(prefix=".publish-",dir=self.candidates) as tmp:
            staging=Path(tmp)/"payload"
            shutil.copytree(folder,staging)
            for fname,key in (("native.pt","native_sha256"),("recovery.pt","recovery_sha256")):
                verify_sha256(staging/fname,record[key])
            checkpoint.atomic_json(staging/"publication.json",{"record":record,"matching_boundary":True})
            if target.exists():
                raise FileExistsError("A candidate cannot permanently overwrite an earlier promoted boundary")
            staging.rename(target)
        item["native"]=str(target/"native.pt")
        pinned={j["start"]["name"] for j in self.active.values() if j["start"]}
        for old in self.candidate:
            if old not in retained and old["name"] not in pinned:
                shutil.rmtree(self.out/old["relative_dir"])
        self.candidate=retained+[x for x in self.candidate if x not in retained and x["name"] in pinned]
        self.note("preserved_matched_boundary",candidate=name,record=record["boundary"],success=record["successful"],
                  length=length,usable=score["usable"],pairs=score["paired_usable"],native_sha256=record["native_sha256"],
                  recovery_sha256=record["recovery_sha256"])
        return item

    def retain_unscored(self,job):
        try:
            if not (job["directory"]/"latest.json").is_file():
                return
            record,source=self.same_boundary(job,"latest.json")
            if record["score"] or (self.unscored_recovery and self.unscored_recovery["record"]["successful"]>=record["successful"]):
                return
            target=self.out/"unscored_recovery"/job["label"]
            target.parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".recovery-",dir=target.parent) as temp:
                staged=Path(temp)/"payload"
                shutil.copytree(source,staged)
                verify_sha256(staged/"native.pt",record["native_sha256"])
                verify_sha256(staged/"recovery.pt",record["recovery_sha256"])
                checkpoint.atomic_json(staged/"publication.json",{"record":record,"matching_boundary":True})
                staged.rename(target)
            if self.unscored_recovery:
                shutil.rmtree(self.out/self.unscored_recovery["relative_dir"])
            self.unscored_recovery={"relative_dir":str(target.relative_to(self.out)),"record":record}
            self.note("unscored_recovery_preserved",name=job["label"],boundary=record["boundary"])
        except (OSError,KeyError,ValueError,RuntimeError) as exc:
            self.note("unscored_recovery_rejected",name=job["label"],reason=str(exc))

    def process_due(self,gpu,job):
        proc=job["process"]
        code=proc.poll()
        if code is None:
            elapsed=time.monotonic()-job["begin"]
            if self.remaining()<105 or self.stopped or self.available_disk()<550_000_000 or elapsed>job["wall"]+70:
                self.stop(job,"deadline, interruption, disk pressure or worker timeout")
            elif self.remaining()>480:
                records=jsonl(job["directory"]/"metrics.jsonl")
                evaluation=[x for x in records if x["event"]=="eval"]
                if len(evaluation)>job["reported"]:
                    job["reported"]=len(evaluation)
                    decision=portfolio.stalled(evaluation)
                    if decision:
                        self.stop(job,decision)
            if job["stopping"] and time.monotonic()-job["stopping"][1]>100:
                proc.kill()
            return
        del self.active[gpu]
        issue=None if code==0 else reason(job["stdout"])
        summary=read(job["directory"]/"summary.json") if (job["directory"]/"summary.json").is_file() else None
        if (issue=="unexpected" and not job["stopping"] and not job["attempted_resume"] and self.remaining()>600
                and (job["directory"]/"latest.json").is_file()):
            try:
                self.same_boundary(job,"latest.json")
                job["attempted_resume"]=True
                self.recovery_events.append({"name":job["label"],"exact":True,"reason":issue})
                (job["directory"]/"summary.json").unlink(missing_ok=True)
                self.launch(job["trial"],gpu,job["config"],min(job["wall"],self.remaining()-150),
                            existing=job,start=job["start"])
                return
            except (OSError,ValueError,RuntimeError,KeyError) as exc:
                self.note("invalid_recovery",name=job["label"],reason=str(exc))
        candidate=None
        if issue not in ("integrity","data"):
            try:
                candidate=self.preserve(job)
            except (OSError,ValueError,RuntimeError,KeyError) as exc:
                self.note("rejected_candidate",name=job["label"],reason=str(exc))
                self.errors.append(f"{job['label']} candidate failed verification")
        if issue in ("evaluation","evaluation_attention") or (candidate is None and issue not in ("integrity","data")):
            self.retain_unscored(job)
        record={"name":job["label"],"gpu":gpu,"reason":issue or (job["stopping"] or [None])[0],
                "exit_code":code,"config":job["config"],"runtime_s":time.monotonic()-job["begin"],
                "summary":summary,"retained":None if candidate is None else candidate["name"]}
        self.history.append(record)
        self.note("arm_finished",**record)
        if issue=="device":
            self.cooldown[gpu]=time.monotonic()+125
        if issue in ("integrity","data"):
            self.errors.append(f"{job['label']}: {issue}")
            self.exit_reason="unsafe asset or dataset integrity failure"
            self.stopped=True
        elif issue in ("oom","device") and not job["label"].endswith("-retry") and self.remaining()>420:
            cfg={**job["trial"].config,"name":job["label"]+"-retry"}
            cfg["micro"]=max(1,job["config"].get("micro",8)//2)
            self.retry.append(job["trial"].clone(name=cfg["name"],config=cfg,parent=candidate["name"] if candidate else job["trial"].parent))
            self.recovery_events.append({"name":job["label"],"exact":False,"reason":issue,"micro":cfg["micro"]})
        elif issue is not None:
            self.errors.append(f"{job['label']}: {issue}")
            key=portfolio.profile_key(job["config"])
            if issue in ("attention","evaluation_attention") and key!="short":
                self.profiles_ok[key]=False
                self.note("profile_disabled",profile=key,arm=job["label"],reason=issue)
        self.remove_worker_boundaries(job)

    def loop(self):
        no_device_since=None
        while self.active or (self.remaining()>240 and not self.stopped):
            for gpu,job in list(self.active.items()):
                self.process_due(gpu,job)
            if self.stopped:
                for job in self.active.values():
                    self.stop(job,self.exit_reason)
            elif self.remaining()>240:
                for gpu in self.gpus:
                    if gpu in self.active or self.cooldown.get(gpu,0)>time.monotonic():
                        continue
                    room=self.available_disk()>WORKER_RESERVE
                    if not room:
                        if not self.active:
                            self.exit_reason="insufficient storage for a verified additional boundary"
                            self.stopped=True
                        continue
                    trial=(self.retry.pop(0) if self.retry else
                           self.portfolio.take(self.remaining(),self.profile,self.profiles_ok,
                                               self.candidate+list(self.previous.values()),room))
                    if trial is None:
                        continue
                    if not self.profiles_ok.get(portfolio.profile_key(trial.config),False):
                        self.note("retry_skipped",name=trial.name,reason="profile lost its verified route")
                        continue
                    mode=trial.config.get("mode","full")
                    config,seconds,estimate=portfolio.fit(trial,self.remaining(),self.profile,self.micro[mode])
                    start=next((x for x in self.candidate if x["name"]==trial.parent),self.previous.get(trial.parent))
                    if trial.parent and start is None:
                        self.errors.append(f"{trial.name} referenced unavailable parent and was skipped")
                        continue
                    self.note("allocated",name=trial.name,forecast=estimate,open_fallbacks=len(self.portfolio.waiting))
                    self.launch(trial,gpu,config,seconds,start=start)
            if not self.active:
                waitable=any(value>time.monotonic() for value in self.cooldown.values())
                if self.stopped or self.remaining()<=240:
                    return
                if not self.portfolio.waiting and not self.retry:
                    self.exit_reason="prepared comparisons exhausted or blocked by preflight or promotion evidence"
                    return
                if waitable and min(self.cooldown.get(gpu,0) for gpu in self.gpus)>time.monotonic():
                    no_device_since=no_device_since or time.monotonic()
                    if time.monotonic()-no_device_since>250:
                        self.exit_reason="CUDA availability did not recover"
                        self.errors.append(self.exit_reason)
                        return
                elif not waitable:
                    self.exit_reason="no executable prepared routes remain"
                    return
            else:
                no_device_since=None
            time.sleep(4)

    def report(self):
        runtime=time.monotonic()-self.begin
        telemetry={}
        csv_path=self.out/"gpu_telemetry.csv"
        if csv_path.is_file():
            with csv_path.open() as stream:
                for row in csv.reader(stream):
                    if len(row)>5 and row[1].strip().isdigit() and re.fullmatch(r"\s*\d+\s*%?\s*",row[3]):
                        telemetry.setdefault(row[1].strip(),[]).append(int(row[3].strip().rstrip("%").strip()))
        usage={gpu:{"samples":len(values),"mean_utilization_pct":statistics.mean(values),
                    "median_utilization_pct":statistics.median(values),"peak_utilization_pct":max(values)}
               for gpu,values in telemetry.items()}
        confirmation=read(self.out/"confirmation.json") if (self.out/"confirmation.json").exists() else None
        report={"status":self.status,"exit_reason":self.exit_reason,"runtime_s":runtime,"budget_s":self.budget,
                "unspent_training_seconds":max(0,self.budget-runtime),"billing_factor":self.args.charge,
                "arms":self.history,"gpu_utilization":usage,"preflight":self.preflight,
                "candidates":[{k:v for k,v in item.items() if k!="native"} for item in self.candidate],
                "fallbacks_excluded":self.portfolio.dropped,"fallbacks_unused":[x.name for x in self.portfolio.waiting],
                "exact_or_fresh_recovery":self.recovery_events,"unscored_recovery":self.unscored_recovery,"errors":self.errors,
                "confirmation_path":"confirmation.json" if confirmation else None,
                "frozen_behavior":"PENDING_LOCAL_REVIEW","frozen_retention":"PENDING_LOCAL_REVIEW",
                "quality_status":"PROVISIONAL_ONLY","separate_context_profile_required":True}
        checkpoint.atomic_json(self.out/"session_report.json",report)
        lines=[f"# LifeLM campaign V2 · {self.status}","",
               f"Elapsed {runtime/3600:.2f} hours. End reason: {self.exit_reason}.","",
               "Original frozen behavior and per-domain retention remain pending local evaluation.","",
               "| Arm | Device | Applied updates | Reason |","|---|---:|---:|---|"]
        for row in self.history:
            summary=row["summary"] or {}
            lines.append(f"| {row['name']} | {row['gpu']} | {summary.get('successful','—')} | {row['reason'] or summary.get('end_reason','completed')} |")
        lines+=["","## Provisional candidates",""]
        for item in self.candidate:
            doc=item["receipt"]
            score=doc["score"]
            detail=confirmation.get(item["name"],{}) if confirmation else {}
            cap=item["length"]
            lines.append(f"- {item['name']} at {doc['successful']} applied updates, context profile {cap}. "
                         f"Adaptive usable {score['usable']}/{score['decoded']}, conditional pairs {score['paired_usable']}/{score['paired_n']}. "
                         f"Native `{doc['native_sha256']}`, matching recovery `{doc['recovery_sha256']}`."
                         + (f" Confirmation usable {detail['usable']}/{detail['decoded']}." if detail and "usable" in detail else ""))
        if not self.candidate:
            lines.append("No candidate survived.")
        lines+=["","## Recovery and review","",
                "Retrieve the small session, preflight, confirmation and decision reports. Keep the candidate directories in the committed private output.",
                "Continue exactly only from a matching recovery pair under its original configuration. A different recipe starts from native weights with a fresh optimizer.",""]
        if self.errors:
            lines+=["## Failures",""]+[f"- {err}" for err in self.errors]
        checkpoint.atomic_write(self.out/"SESSION_REPORT.md",lambda stream:stream.write(("\n".join(lines)+"\n").encode()))
        self.note(f"CAMPAIGN {self.status}",runtime_s=runtime,retained=len(self.candidate),
                  unscored_recovery=bool(self.unscored_recovery))

    def confirm(self):
        if not self.candidate or self.stopped:
            return
        queue=list(self.candidate)
        runners={}
        prefix=[sys.executable,"-B","-m","lifelm_campaign_v2.confirm","--base",str(self.args.base),
                "--tokenizer",str(self.args.tokenizer)]
        deadline=self.end+700
        collected={}
        while (queue or runners) and time.monotonic()<deadline and not self.stopped:
            for gpu in self.gpus:
                if gpu not in runners and queue and self.cooldown.get(gpu,0)<=time.monotonic():
                    item=queue.pop(0)
                    target=self.out/f"confirmation-{item['name']}.json"
                    cmd=prefix+["--device",f"cuda:{gpu}","--native",item["native"],"--receipt",
                                str(Path(item["native"]).parent/"publication.json"),"--out",str(target)]
                    with target.with_suffix(".log").open("w") as log:
                        proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    runners[gpu]=(proc,item["name"],target)
            for gpu,(proc,name,target) in list(runners.items()):
                code=proc.poll()
                if code is not None:
                    del runners[gpu]
                    if code==0 and target.exists():
                        collected[name]=read(target)
                    else:
                        self.errors.append(f"Reserved evaluation failed for {name}")
            if queue or runners:
                time.sleep(4)
        for proc,name,_ in runners.values():
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            self.errors.append(f"Reserved evaluation time cap for {name}")
        if queue:
            self.errors.append("Reserved confirmation did not cover every candidate")
        if collected:
            checkpoint.atomic_json(self.out/"confirmation.json",collected)

    def run(self):
        def interrupt(*_):
            self.stopped=True
            self.exit_reason="external termination request"
        for sig in (signal.SIGTERM,signal.SIGINT):
            signal.signal(sig,interrupt)
        telemetry=None
        try:
            self.initialise()
            with (self.out/"gpu_telemetry.csv").open("w") as output:
                telemetry=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total",
                                            "--format=csv","-l","10"],stdout=output,stderr=subprocess.STDOUT)
            self.run_preflight()
            self.exit_reason="productive wall-clock boundary"
            self.loop()
            self.confirm()
            self.status=("SUCCESS" if self.candidate and not self.errors and not self.stopped else
                         "PARTIAL" if self.candidate else "FAILURE")
        except Exception as exc:
            self.errors.append(repr(exc))
            self.note("fatal_stop",detail=repr(exc))
            self.status="PARTIAL" if self.candidate and self.profiles_ok["short"] else "FAILURE"
        finally:
            for job in self.active.values():
                self.stop(job,"campaign finalization")
            for job in self.active.values():
                try:
                    job["process"].wait(timeout=60)
                except subprocess.TimeoutExpired:
                    job["process"].kill()
                    job["process"].wait()
                if not job["preflight"]:
                    try:
                        if self.preserve(job) is None:
                            self.retain_unscored(job)
                        self.remove_worker_boundaries(job)
                    except (ValueError,RuntimeError,OSError,KeyError) as exc:
                        self.errors.append(str(exc))
            if telemetry:
                telemetry.terminate()
                try:
                    telemetry.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    telemetry.kill()
                    telemetry.wait()
            if not (self.out/"preflight_status.json").exists():
                checkpoint.atomic_json(self.out/"preflight_status.json",{"status":"FAIL","arms":self.preflight,"errors":self.errors})
            self.report()
        return self.status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("base","tokenizer","legacy","out","prior"):
        parser.add_argument("--"+key,required=key in ("base","tokenizer","out"),type=lambda s:Path(s).resolve())
    parser.add_argument("--legacy-sha256")
    parser.add_argument("--prior-sha256")
    parser.add_argument("--hours",type=float,default=11)
    parser.add_argument("--quota",type=float,default=29.38)
    parser.add_argument("--charge",type=int,default=1)
    parser.add_argument("--setup",type=float,default=0)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    return Campaign(args).run()


if __name__=="__main__":
    raise SystemExit(1 if main()=="FAILURE" else 0)
