"""Reuse the V2.1 optimizer and CUDA evaluation paths with Session 2 data."""

import json
from pathlib import Path

from lifelm_campaign_v2 import evaluation, train
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, file_sha256

from . import curriculum
from .policy import checkpoint_quality


def summarize_new(report):
    examples=report["cases_detail"]
    selected=[(name,row) for name,row in examples.items()
              if name.startswith("s2-") and "response" in row and row["prompt_tokens"]<=2048]
    pairs={}
    for name,row in selected:
        pairs.setdefault(name.rsplit("-",1)[0],[]).append(row)
    return {"new_short_usable":sum(row["usable"] for _,row in selected),
            "new_short_decoded":len(selected),
            "new_short_families":len({row["family"] for _,row in selected if row["usable"]}),
            "new_short_pairs":sum(len(pair)==2 and all(row["usable"] for row in pair)
                                  and pair[0]["expected"]!=pair[1]["expected"] for pair in pairs.values())}


class Experiment(train.Experiment):
    def bind_curriculum(self):
        self.identity["curriculum"]={
            "version":curriculum.VERSION,
            "sha256":file_sha256(Path(curriculum.__file__)),
            "worker_sha256":file_sha256(Path(__file__)),
            "selection_sha256":file_sha256(Path(__file__).with_name("policy.py")),
        }

    def __init__(self,args,config):
        super().__init__(args,config)
        self.bind_curriculum()

    def restore(self):
        self.bind_curriculum()
        super().restore()

    def make(self,length,path,digest):
        # Recovery carries the complete model and optimizer. The parent digest
        # remains bound by identity even if an intermediate native was pruned.
        if self.args.resume and digest==self.start_sha:
            return super().make(length,self.args.base,CHECKPOINT_SHA256)
        return super().make(length,path,digest)

    def evaluate(self,base):
        score=super().evaluate(base)
        score.update(summarize_new(score))
        proof={"attempt":self.attempt,"successful":self.success,"summary":{k:v for k,v in score.items() if k!="cases_detail"},
               "cases":{name:row for name,row in score["cases_detail"].items() if "response" in row}}
        with (self.out/"generations.jsonl").open("a") as stream:
            stream.write(json.dumps(proof,ensure_ascii=False,allow_nan=False)+"\n")
        return score


def main():
    curriculum.install()
    evaluation.strength=checkpoint_quality
    train.Experiment=Experiment
    train.main()


if __name__=="__main__":
    main()
