"""Reserved confirmation of one provisional candidate, without changing selection."""

import argparse
import json
from pathlib import Path

import torch

from lifelm_posttrain_v1 import checkpoint
from lifelm_posttrain_v1.data import load_tokenizer
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256
from . import data,evaluation,learning


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("base","tokenizer","native","receipt","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--device",default="cuda:0")
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device=torch.device(args.device)
    t=load_tokenizer(args.tokenizer)
    pub=json.loads(args.receipt.read_text())
    meta=pub["record"]
    cfg=meta["identity"]["config"]
    length=cfg["length"]
    encoded=[data.encode(item,t,length) for item in data.evaluation("confirmation",length)]
    held=dict(data.anchors("heldout",t))
    baseline=learning.Student(checkpoint.MODEL_CONFIG,length,cfg["rope"])
    baseline.load_state_dict(checkpoint.starting_weights(args.base,CHECKPOINT_SHA256,False),strict=True)
    baseline.to(device)
    torch.set_float32_matmul_precision("highest")
    base=evaluation.evaluate(baseline,encoded,t,device,held,min(90,len(encoded)))
    baseline.load_state_dict(checkpoint.starting_weights(args.native,meta["native_sha256"],True),strict=True)
    score=evaluation.evaluate(baseline,encoded,t,device,held,min(90,len(encoded)))
    score["base"]={k:v for k,v in base.items() if k!="cases_detail"}
    score["anchor_delta"]={k:v-base["anchor_nll"][k] for k,v in score["anchor_nll"].items()}
    score["base_generations"]={k:r for k,r in base["cases_detail"].items() if "response" in r}
    checkpoint.atomic_json(args.out,score)


if __name__=="__main__":
    main()
