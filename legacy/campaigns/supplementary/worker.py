"""Persistent production worker transport with supplementary evaluation handlers."""
import gc
import os
import time

import torch

from campaign import causal, research, worker
from campaign.gate import verify
from campaign.scoring import ItemUnavailable
from campaign.store import read_json

from . import science
from .assets import Models
from .design import language_cases


class Engine:
    def __init__(self, root, device):
        self.assets = Models(root["assets"])
        self.bank_path = root["bank"]
        self.bank = None
        self.device = device
        self.key = self.model = self.tokenizer = self.means = self.reference = None
        self.mode = None

    def model_for(self, key):
        if key != self.key:
            self.model = None
            self.means = None
            self.key = None
            gc.collect()
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
            self.model, self.tokenizer = self.assets.load(key, self.device)
            self.key = key
        return self.model, self.tokenizer

    def execute(self, job, deadline):
        kind = job["kind"]
        if kind == "probe_ok":
            return [{"value": 42}], {}
        if kind == "probe_crash":
            os._exit(90)
        start = time.monotonic()
        model, tokenizer = self.model_for(job["model"])
        if kind == "gate":
            report = verify(model, tokenizer)
            self.mode = report["mode"]
            return [report], {"model_load_seconds": time.monotonic()-start}
        if self.mode is None:
            final, tokenizer = self.model_for("final")
            self.mode = verify(final, tokenizer)["mode"]
            model, tokenizer = self.model_for(job["model"])
        if self.mode == "disabled":
            raise ItemUnavailable("Worker failed frozen reference parity")
        load_seconds = time.monotonic()-start
        items = job.get("items", ())
        meta = {"model_load_seconds":load_seconds}
        if kind == "perturb":
            if self.means is None and any(s["op"].endswith("_mean") for s in job["specs"]):
                self.means = science.calibration(model,tokenizer,language_cases("calibration",32))
            result = science.perturb(model,tokenizer,items,job["specs"],self.means,deadline)
        elif kind == "patch":
            result = science.patch(model,tokenizer,items,job["layers"],deadline)
        elif kind == "induction":
            result = causal.induction(model,tokenizer,job["seeds"],target_heads=job["heads"],discovery=job["discovery"])
        elif kind == "context":
            if self.mode == "forward_only":
                items = [x | {"decode":False} for x in items]
                meta["decoding_disabled"] = "Generation gate permits forward scoring only"
            result = science.contexts(model,tokenizer,items,deadline)
        elif kind == "benchmark":
            if self.bank is None:
                self.bank = read_json(self.bank_path)
            name = job["benchmark"]
            entries = [self.bank[name][item] for item in job["item_ids"]]
            if name == "gsm8k":
                entries = [r | {"kind":"numeric","task":name,"gsm8k":True} for r in entries]
            result = science.benchmark(model,tokenizer,job | {"items":entries},self.mode,deadline)
        elif kind == "generation":
            result, meta2 = worker.generated(model,tokenizer,job,self.mode,deadline)
            meta.update(meta2)
        elif kind == "tools":
            result = science.tools(model,tokenizer,items,self.mode,deadline,job["seed"],job["id"])
        elif kind == "representation":
            result = science.representation(model,tokenizer,items,deadline)
        elif kind in {"cross_cka","drift"}:
            if self.reference is None:
                self.reference,_ = self.assets.load("base",self.device)
            if kind == "cross_cka":
                data = research.representation(model,self.reference,tokenizer,[r["prompt"] for r in items])
                result = data["representation"]
                for row in result:
                    row["item_ids"] = [r["id"] for r in items]
            else:
                result = causal.drift(self.reference,model,rank=24,short=False)
        elif kind == "spectrum":
            result = science.weight_spectra(model,job["layers"],job["rank"],job["repeat"],deadline)
        elif kind == "numerical":
            result = science.numerical(model,tokenizer,items,deadline)
        elif kind == "efficiency":
            if self.mode == "forward_only":
                raise ItemUnavailable("Generation gate permits forward scoring only")
            result = science.efficiency(model,tokenizer,items,deadline)
        else:
            raise ValueError(f"Unknown supplementary job kind: {kind}")
        return result, meta


def process_main(conn, root, device, threads):
    # This injection is confined to each spawned process in the notebook's isolated module tree.
    worker.Engine = Engine
    worker.process_main(conn, root, device, threads)
