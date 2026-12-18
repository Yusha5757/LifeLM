"""Single-device online curriculum training, verified native exports and exact recovery."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import signal
import sys
import tempfile
import time

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from lifelm_posttrain_v1 import checkpoint
from lifelm_posttrain_v1.data import fingerprint, load_tokenizer
from lifelm_posttrain_v1.objectives import configure_updates, native_state
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, TOKENIZER_SHA256, file_sha256, verify_sha256
from . import data, evaluation, learning

SOURCE = Path(__file__).resolve().parent


class ForwardOverflow(FloatingPointError):
    """A nonfinite forward detected before the optimizer or scaler changed."""


class EvaluationFailure(RuntimeError):
    """A recoverable evaluation infrastructure failure with a saved training boundary."""


@dataclass(frozen=True)
class Config:
    name: str
    seed: int = 9513
    mix: str = "balanced"
    mode: str = "full"
    length: int = 2048
    rope: str = "pi"
    lr: float = 8e-6
    eos: float = .65
    pair: float = .16
    first: float = 1.
    anchor: float = .35
    replay_ce: float = 0.0
    micro: int = 8
    batch: int = 32
    steps: int = 4000
    warmup: int = 160
    interval: int = 500
    evaluation_rows: int = 28
    legacy_percent: int = 10
    precision: str = "fp16"
    stage: str = "screen"
    rank: int = 16
    vocab_cap_positions: int = 4096

    def validate(self, device):
        integers = (self.seed,self.length,self.micro,self.batch,self.steps,self.warmup,self.interval,
                    self.evaluation_rows,self.rank,self.vocab_cap_positions)
        floats = (self.lr,self.eos,self.pair,self.first,self.anchor,self.replay_ce)
        if (any(type(x) is not int or x<1 for x in integers) or any(not math.isfinite(x) or x<0 for x in floats)
                or self.lr<=0 or self.eos<=0 or self.first<1 or self.batch%2 or self.mix not in data.MIX
                or self.mode not in ("full","lora") or self.length not in (2048,4096,8192)
                or not 0<=self.legacy_percent<=40 or self.precision not in ("fp32","fp16")
                or (self.precision=="fp16" and device.type!="cuda")):
            raise ValueError("Invalid arm configuration")


class Experiment:
    def __init__(self, args, config):
        self.args,self.c=args,config
        self.device=torch.device(args.device)
        self.c.validate(self.device)
        self.tokenizer=load_tokenizer(args.tokenizer)
        self.amp=config.precision=="fp16"
        self.data_split="preflight" if args.preflight else "train"
        self.stop=False
        self.clock=time.monotonic
        self.initial=self.clock()
        self.deadline=self.initial+args.seconds
        self.out=args.out
        if not args.resume:
            self.out.mkdir(parents=True,exist_ok=False)
        self.metrics=self.out/"metrics.jsonl"
        self.success=0
        self.attempt=0
        self.totals={"examples":0,"input_tokens":0,"supervised_answer_tokens":0,"eos_tokens":0,"anchor_tokens":0,
                     "contrast_examples":0,"long_examples":0,"skips":0}
        self.best_score=None
        self.start=args.start or args.base
        self.start_sha=args.start_sha256 or CHECKPOINT_SHA256
        self.native_base=checkpoint.starting_weights(args.base,CHECKPOINT_SHA256,False)
        files=[SOURCE/name for name in ("data.py","evaluation.py","learning.py","train.py")]
        root=SOURCE.parent
        files += [root/"lifelm_v02_week_3/transformer.py",root/"lifelm_v02_week_3/inference/context.py",
                  root/"lifelm_v02_week_3/inference/prompting.py",root/"lifelm_posttrain_v1/objectives.py"]
        self.identity={"schema":2,"base_sha256":CHECKPOINT_SHA256,"start_sha256":self.start_sha,
                       "data_version":data.VERSION,"data_split":self.data_split,"tokenizer_sha256":TOKENIZER_SHA256,
                       "legacy_sha256":file_sha256(args.legacy) if args.legacy else None,
                       "source_sha256":{str(path.relative_to(root)):file_sha256(path) for path in files},
                       "config":asdict(config),"torch":str(torch.__version__),"cuda":torch.version.cuda,
                       "device":torch.cuda.get_device_name(self.device) if self.device.type=="cuda" else "cpu",
                       "python":sys.version.split()[0],"threads":torch.get_num_threads()}
        self.end_reason="completed schedule"
        self.total_memory=0
        if self.device.type=="cuda":
            torch.cuda.set_device(self.device)
            self.free_before,self.total_memory=torch.cuda.mem_get_info(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self.model=self.make(config.length,self.start,self.start_sha)
        configure_updates(self.model,config.mode,config.rank,2*config.rank)
        self.model.to(self.device)
        decay=[p for p in self.model.parameters() if p.requires_grad and p.ndim>=2]
        no_decay=[p for p in self.model.parameters() if p.requires_grad and p.ndim<2]
        self.params=decay+no_decay
        self.optim=torch.optim.AdamW([{"params":decay,"weight_decay":.01},{"params":no_decay,"weight_decay":0}],
                                     lr=config.lr, betas=(.9,.95), fused=self.device.type=="cuda")
        warm=min(config.warmup,max(1,config.steps//8))
        self.scheduler=torch.optim.lr_scheduler.LambdaLR(self.optim,lambda step:(step+1)/warm if step<warm else
            .15+.85*(1+math.cos(math.pi*min(1.,(step-warm)/max(1,config.steps-warm))))/2)
        self.scaler=torch.amp.GradScaler("cuda",enabled=self.amp,init_scale=1024.)
        self.teacher=None
        if config.anchor:
            self.teacher=self.make(2048,args.base,CHECKPOINT_SHA256).to(self.device).eval().requires_grad_(False)
        self.heldout=dict(data.anchors("heldout",self.tokenizer))
        self.anchors=dict(data.anchors("train",self.tokenizer))
        self.legacy=data.legacy_file(args.legacy) if args.legacy and config.legacy_percent else []
        self.eval_cases=[data.encode(case,self.tokenizer,config.length) for case in
                         data.evaluation("adaptive",config.length,quick=args.preflight)]
        if args.resume:
            self.restore()

    def make(self,length,path,digest):
        if digest==CHECKPOINT_SHA256:
            state=self.native_base
        else:
            state=checkpoint.starting_weights(path,digest,True)
        model=learning.Student(checkpoint.MODEL_CONFIG,length,self.c.rope)
        model.load_state_dict(state,strict=True)
        return model

    def log(self,event,**data):
        value={"event":event,"attempt":self.attempt,"successful":self.success,
               "elapsed_s":round(self.clock()-self.initial,3),**data}
        with self.metrics.open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(value,allow_nan=False)+"\n")
        if event!="update" or self.attempt<=4 or self.attempt%100==0:
            print(json.dumps(value,allow_nan=False),flush=True)

    def sync(self):
        if self.device.type=="cuda":
            torch.cuda.synchronize(self.device)

    def record_rows(self):
        generated=list(data.cases(self.data_split,self.c.mix,self.attempt,
                                  self.c.batch,self.c.seed,self.c.length,max(20,self.c.steps//3)))
        rng=random.Random(data.seed_for(self.c.name,self.c.seed,self.attempt,"legacy"))
        # Replace whole pairs so a preference experiment remains balanced on its generated cases.
        for j in range(0,len(generated),2):
            if self.legacy and not generated[j].evidence and rng.randrange(100)<self.c.legacy_percent:
                generated[j:j+2]=[data.from_legacy(self.legacy[rng.randrange(len(self.legacy))]) for _ in range(2)]
        result=[]
        for row in generated:
            result.append(data.encode(row,self.tokenizer,self.c.length))
        return result

    def replay(self,amp):
        rng=random.Random(data.seed_for(self.c.seed,self.attempt,"truth-anchors"))
        pool=[]
        for _,rows in self.anchors.items():
            pool.append(rng.choice(rows))
        width=max(map(len,pool))-1
        inputs=torch.zeros((len(pool),width),dtype=torch.long)
        select,targets=[],[]
        for j,ids in enumerate(pool):
            inputs[j,:len(ids)-1]=torch.tensor(ids[:-1])
            select.extend(range(j*width,j*width+len(ids)-1))
            targets.extend(ids[1:])
        x=inputs.to(self.device)
        select=torch.tensor(select,device=self.device)
        y=torch.tensor(targets,device=self.device)
        with torch.autocast(self.device.type,dtype=torch.float16,enabled=amp):
            player=self.model.supervised_logits(x,select).float()
            with torch.no_grad():
                mentor=self.teacher.supervised_logits(x,select).float() if self.teacher is not None else None
        kl=F.kl_div(F.log_softmax(player,-1),F.log_softmax(mentor,-1),reduction="batchmean",log_target=True) if mentor is not None else player.new_zeros(())
        ce=F.cross_entropy(player,y)
        if not torch.isfinite(kl + ce).item():
            raise ForwardOverflow("Nonfinite anchor objective")
        self.scaler.scale(self.c.anchor*kl+self.c.replay_ce*ce).backward()
        return float(kl.detach()),float(ce.detach()),len(targets)

    def update(self,rows,amp):
        opt,scale,c=self.optim,self.scaler,self.c
        self.model.train()
        opt.zero_grad(set_to_none=True)
        answer_count=sum(len(x.answer) for x in rows)
        contrast_count=sum(x.divergence is not None for x in rows)
        denom=answer_count + (c.eos+c.first-1)*len(rows)
        instruction=preference=0.
        long_path=c.length>2048 and self.device.type=="cuda"
        attention=sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]) if long_path else nullcontext()
        with attention:
            for chunk in learning.batches(rows,c.micro,c.vocab_cap_positions):
                x,idx,y,m,f=learning.pack(chunk,self.device)
                with torch.autocast(self.device.type,dtype=torch.float16,enabled=amp):
                    logits=self.model.supervised_logits(x,idx)
                pos,neg,_,_=learning.losses(logits,y,m,c.eos,f,c.first)
                total=pos/denom+c.pair*neg/max(1,contrast_count)
                if not torch.isfinite(total).item():
                    raise ForwardOverflow("Nonfinite instruction/contrastive objective")
                scale.scale(total).backward()
                instruction+=float(pos.detach())
                preference+=float(neg.detach())
        kl,ce,replay=self.replay(amp) if c.anchor or c.replay_ce else (0.,0.,0)
        scale.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(self.params,1.)
        before=scale.get_scale()
        if not scale.is_enabled() and not torch.isfinite(norm).item():
            raise FloatingPointError("Nonfinite FP32 gradient")
        scale.step(opt)
        scale.update()
        applied=scale.get_scale()>=before
        if applied:
            if not torch.isfinite(norm).item():
                raise FloatingPointError("Optimizer applied a nonfinite gradient")
            self.scheduler.step()
            self.success+=1
            exposure={"input_tokens":sum(len(x.prompt)+len(x.answer) for x in rows),
                      "examples":len(rows),"supervised_answer_tokens":answer_count,"eos_tokens":len(rows),
                      "contrast_examples":contrast_count,"anchor_tokens":replay,
                      "long_examples":sum(len(x.prompt)>2048 for x in rows)}
            for key,value in exposure.items():
                self.totals[key]+=value
        else:
            self.totals["skips"]+=1
        self.sync()
        return {"applied":applied,"grad_norm":float(norm) if torch.isfinite(norm).item() else None,
                "sft":instruction/denom,"contrast":preference/max(1,contrast_count),"kl":kl,"anchor_ce":ce,
                "input_tokens":sum(len(x.prompt)+len(x.answer) for x in rows),"target_tokens":answer_count+len(rows),
                "long_examples":sum(len(x.prompt)>2048 for x in rows),"lr":opt.param_groups[0]["lr"],
                "amp_scale":scale.get_scale()}

    def restore(self):
        p=json.loads((self.out/"latest.json").read_text())
        root=validate_pair(self.out,p)
        payload=torch.load(root/"recovery.pt",weights_only=True,map_location="cpu",mmap=True)
        if payload["identity"]!=self.identity:
            raise ValueError("Exact recovery requires the same code, configuration, devices, start bytes and data")
        self.model.load_state_dict(payload["model"],strict=True)
        self.optim.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        self.scaler.load_state_dict(payload["scaler"])
        checkpoint.restore_rng(payload["rng"],self.device)
        self.attempt,self.success,self.totals=payload["attempt"],payload["success"],payload["totals"]
        self.best_score=payload["best_score"]
        latest_score=p.get("score")
        if latest_score and (evaluation.strength(latest_score),-max(latest_score["anchor_delta"].values()))==self.best_score:
            checkpoint.atomic_json(self.out/"best.json",p)
        # A killed process can leave an unpublished transaction or boundary after latest.json.
        for path in self.out.glob(".boundary-*"):
            if path.is_dir():
                shutil.rmtree(path)
        for path in self.out.glob("boundary-*"):
            if re.fullmatch(r"boundary-[0-9]{8}",path.name) and int(path.name[9:])>self.attempt:
                shutil.rmtree(path)

    def save(self,score):
        current=(evaluation.strength(score),-max(score["anchor_delta"].values())) if score else None
        incoming=bool(current and (self.best_score is None or current>self.best_score))
        if incoming:
            self.best_score=current
        name=f"boundary-{self.attempt:08d}"
        boundary=fingerprint({"identity":self.identity,"attempt":self.attempt,"successful":self.success,
                              "totals":self.totals})
        recovery={"identity":self.identity,"model":self.model.state_dict(),"optimizer":self.optim.state_dict(),
                  "scheduler":self.scheduler.state_dict(),"scaler":self.scaler.state_dict(),
                  "rng":checkpoint.capture_rng(self.device),"attempt":self.attempt,"success":self.success,
                  "totals":self.totals,"boundary":boundary,"best_score":self.best_score}
        export={"model":native_state(self.model),"model_config":checkpoint.MODEL_CONFIG,
                "base_sha256":CHECKPOINT_SHA256,"step":self.success,"train_size":self.totals["examples"],
                "identity":self.identity,"totals":self.totals,"boundary":boundary,"attempt":self.attempt,
                "context_profile":{"trained_positions":self.c.length,"rope":self.c.rope}}
        if any(tensor.dtype!=torch.float32 or not torch.isfinite(tensor).all().item() for tensor in export["model"].values()):
            raise FloatingPointError("Native export is not finite FP32")
        with tempfile.TemporaryDirectory(prefix=".boundary-",dir=self.out) as staging:
            root=Path(staging)
            checkpoint.atomic_torch(root/"recovery.pt",recovery)
            checkpoint.atomic_torch(root/"native.pt",export)
            if score:
                checkpoint.atomic_json(root/"score.json",score)
            receipt={"folder":name,"attempt":self.attempt,"successful":self.success,"boundary":boundary,"identity":self.identity,
                     "native_sha256":file_sha256(root/"native.pt"),"recovery_sha256":file_sha256(root/"recovery.pt"),
                     "score":{k:v for k,v in score.items() if k!="cases_detail"} if score else None}
            checkpoint.atomic_json(root/"receipt.json",receipt)
            root.rename(self.out/name)
            root=self.out/name
        validate_pair(self.out,receipt,compare=False)
        checkpoint.atomic_json(self.out/"latest.json",receipt)
        if incoming:
            checkpoint.atomic_json(self.out/"best.json",receipt)
        keep={name}
        best=self.out/"best.json"
        if best.is_file():
            keep.add(json.loads(best.read_text())["folder"])
        for directory in self.out.glob("boundary-*"):
            if directory.name not in keep:
                shutil.rmtree(directory)
        self.log("boundary",record=receipt)

    def evaluate(self,base):
        self.model.zero_grad(set_to_none=True)
        try:
            report=evaluation.evaluate(self.model,self.eval_cases,self.tokenizer,self.device,self.heldout,
                                       min(4,self.c.evaluation_rows) if self.args.preflight else self.c.evaluation_rows,
                                       probe=self.args.preflight)
        except RuntimeError as exc:
            if not isinstance(exc,torch.OutOfMemoryError) and not evaluation.backend_unavailable(exc):
                raise
            problem = "evaluation allocation failed" if isinstance(exc,torch.OutOfMemoryError) else "evaluation SDPA unavailable"
        except FloatingPointError:
            problem = "evaluation returned nonfinite logits or metrics"
        else:
            report["anchor_delta"]={name:score-base[name] for name,score in report["anchor_nll"].items()}
            return report
        # Save the real, completed optimizer boundary without a score or promotion.
        if self.device.type=="cuda":
            torch.cuda.empty_cache()
        self.save(None)
        self.log("evaluation_failure",reason=problem,recovery_preserved=True)
        raise EvaluationFailure(problem)

    @torch.inference_mode()
    def verify_preflight_export(self):
        proof=json.loads((self.out/"latest.json").read_text())
        root=validate_pair(self.out,proof,compare=True)
        if not proof["score"] or not proof["score"]["decode_probe"]:
            raise ValueError("Preflight boundary is missing its completed evaluation")
        exported=checkpoint.starting_weights(root/"native.pt",proof["native_sha256"],True)
        native=learning.Student(checkpoint.MODEL_CONFIG,self.c.length,self.c.rope)
        native.load_state_dict(exported,strict=True)
        del exported
        native.to(self.device).eval()
        short=next(row for row in self.eval_cases if len(row.prompt)<=2048)
        native_proof=evaluation.Decoder(native,self.device).probe(short)
        return {"boundary":proof["boundary"],"native_probe":native_proof}

    def run(self):
        self.log("start",config=asdict(self.c),identity=self.identity,nonzero_parameters=sum(t.numel() for t in self.params))
        self.model.train()
        # Measure the reference on held-out prose. Mentors never score instructions for training.
        reference=self.teacher
        if reference is None:
            reference=self.make(2048,self.args.base,CHECKPOINT_SHA256).to(self.device).eval()
        base=evaluation.anchor_nll(reference,self.heldout,self.device)
        del reference
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        last_written=self.attempt
        failures=0
        results=[]
        while not self.stop and self.clock()<self.deadline-12 and self.attempt<self.c.steps:
            if self.args.applied_limit and self.success>=self.args.applied_limit:
                self.end_reason="applied update target met"
                break
            start=self.clock()
            rows=self.record_rows()
            self.attempt+=1
            overflow=False
            try:
                result=self.update(rows,self.amp)
            except ForwardOverflow:
                if not self.amp:
                    raise
                overflow=True
            if overflow:
                # The optimizer and GradScaler have not been entered for this attempt.
                self.log("precision_fallback",reason="nonfinite FP16 forward",precision="fp32")
                result=self.update(rows,False)
            failures=0 if result["applied"] else failures+1
            if failures>=8:
                raise FloatingPointError("Eight consecutive ineffective AMP updates")
            result["seconds"]=self.clock()-start
            results.append(result)
            self.log("update",**result)
            if self.attempt%self.c.interval==0:
                if self.clock()<self.deadline-45 and not self.stop:
                    score=self.evaluate(base)
                    self.log("eval",**{k:v for k,v in score.items() if k!="cases_detail"})
                    self.save(score)
                    last_written=self.attempt
        if self.attempt<self.c.steps and self.end_reason=="completed schedule":
            self.end_reason="graceful interrupt" if self.stop else "time boundary"
        if last_written!=self.attempt and self.success:
            score=self.evaluate(base) if not self.stop and self.clock()<self.deadline+45 else None
            if score:
                self.log("eval",**{k:v for k,v in score.items() if k!="cases_detail"})
            self.save(score)
        verified_export=None
        if self.args.preflight and self.success>=3:
            verified_export=self.verify_preflight_export()
        stable=[row for row in results if row["applied"]][1:]
        if self.device.type=="cuda":
            reserved=torch.cuda.max_memory_reserved(self.device)
            memory={"capacity":self.total_memory,"free_before":self.free_before,"peak_reserved":reserved,
                    "peak_allocated":torch.cuda.max_memory_allocated(self.device),
                    "headroom":self.free_before-reserved}
        else:
            memory=None
        if self.args.preflight:
            if self.success<3 or (self.c.length>2048 and self.totals["long_examples"]<3):
                raise RuntimeError("Required end-to-end preflight updates were not applied")
            if memory and memory["headroom"]<max(2*1024**3,.15*memory["capacity"]):
                raise MemoryError("Preflight GPU headroom below required margin")
        median=lambda key: sorted(row[key] for row in stable)[len(stable)//2] if stable else None
        summary={"status":"PASS","attempt":self.attempt,"successful":self.success,"exposure":self.totals,
                 "end_reason":self.end_reason,"runtime_s":self.clock()-self.initial,"memory":memory,
                 "median_update_s":median("seconds"),"median_input_tokens":median("input_tokens"),
                 "median_target_tokens":median("target_tokens"),"context_kernel":"efficient" if self.c.length>2048 else "auto",
                 "precision":self.c.precision,"verified_export":verified_export}
        checkpoint.atomic_json(self.out/"summary.json",summary)
        self.log("end",result=summary)
        return summary


def validate_pair(out,receipt,compare=False):
    name=receipt["folder"]
    if not re.fullmatch(r"boundary-[0-9]{8}",name) or int(name.split("-")[1])!=receipt["attempt"]:
        raise ValueError("Malformed recovery boundary")
    root=out/name
    if not root.resolve().is_relative_to(out.resolve()):
        raise ValueError("Boundary escapes its run")
    for file,key in (("recovery.pt","recovery_sha256"),("native.pt","native_sha256")):
        verify_sha256(root/file,receipt[key])
    stored=torch.load(root/"recovery.pt",weights_only=True,map_location="cpu",mmap=True)
    exported=torch.load(root/"native.pt",weights_only=True,map_location="cpu",mmap=True)
    state=exported["model"]
    scaled=stored["identity"]["config"]["precision"]=="fp16"
    if (stored["boundary"]!=exported["boundary"] or exported["boundary"]!=receipt["boundary"]
            or stored["identity"]!=exported["identity"] or stored["identity"]!=receipt["identity"]
            or receipt["attempt"]!=stored["attempt"] or stored["attempt"]!=exported["attempt"]
            or receipt["successful"]!=stored["success"] or stored["success"]!=exported["step"]
            or not stored["optimizer"]["state"] or stored["scheduler"]["last_epoch"]!=stored["success"]
            or (scaled and (not stored["rng"]["cuda"].numel() or not math.isfinite(stored["scaler"]["scale"])
                            or stored["scaler"]["scale"]<=0))
            or not stored["rng"]["cpu"].numel() or stored["totals"]!=exported["totals"]
            or exported["model_config"]!=checkpoint.MODEL_CONFIG or sum(x.numel() for x in state.values())!=99_631_744):
        raise ValueError("Recovery and native export do not share an intact optimizer boundary")
    if compare:
        with torch.device("meta"):
            expected=learning.Student(checkpoint.MODEL_CONFIG,2048).state_dict()
        if state.keys()!=expected.keys() or any(t.dtype!=torch.float32 or t.shape!=expected[k].shape
                                                 or not torch.isfinite(t).all().item() for k,t in state.items()):
            raise ValueError("Invalid original architecture native state")
        for key,weight in state.items():
            if key in stored["model"]:
                if not torch.equal(weight,stored["model"][key]):
                    raise ValueError(f"Native tensor differs from its exact recovery: {key}")
            else:
                prefix=key.removesuffix(".weight")
                original=stored["model"][prefix+".base.weight"]
                up=stored["model"][prefix+".up"]
                down=stored["model"][prefix+".down"]
                if not torch.allclose(weight,original+2*(up@down),rtol=2e-6,atol=3e-7):
                    raise ValueError(f"Merged projection differs from its recovery: {key}")
    return root


def arguments():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("base","tokenizer","config","out"):
        parser.add_argument("--"+key,type=lambda p:Path(p).resolve(),required=True)
    for key in ("legacy","start"):
        parser.add_argument("--"+key,type=lambda p:Path(p).resolve())
    parser.add_argument("--start-sha256")
    parser.add_argument("--seconds",type=float,default=1800)
    parser.add_argument("--applied-limit",type=int)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--preflight",action="store_true")
    return parser.parse_args()


def main():
    args=arguments()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(9513)
    random.seed(9513)
    config=Config(**json.loads(args.config.read_text()))
    torch.manual_seed(config.seed)
    exp=Experiment(args,config)
    for signum in (signal.SIGTERM,signal.SIGINT):
        signal.signal(signum,lambda *_:setattr(exp,"stop",True))
    exp.run()


if __name__=="__main__":
    main()
