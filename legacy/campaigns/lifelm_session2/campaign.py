"""Session 2 routing and compact outputs around the verified V2.1 controller."""

import errno
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

from lifelm_campaign_v2 import campaign, portfolio
from lifelm_posttrain_v1 import checkpoint
from lifelm_v02_week_3.inference.load_model import file_sha256, verify_sha256

from . import blend, policy

PLAN = Path(__file__).with_name("plan.json")


def link_or_copy(source,destination):
    try:
        return os.link(source,destination)
    except OSError as error:
        if error.errno not in (errno.EXDEV,errno.EPERM,errno.EOPNOTSUPP,errno.ENOTSUP):
            raise
        return shutil.copy2(source,destination)


def compact_evidence(root):
    """Keep reports, configuration, learning curves and scored text in a small ZIP."""
    archive=root/"analysis_evidence.zip"
    pending=root/".analysis_evidence.zip"
    def include(path):
        name=path.name
        return (name in ("SESSION_REPORT.md","session_report.json","decisions.jsonl","gpu_telemetry.csv",
                         "preflight_status.json","production_started.json","confirmation.json","lineage.json")
                or name.startswith("confirmation-") and path.suffix in (".json",".log")
                or path.is_relative_to(root/"runs") and (name.endswith(".config.json") or name in
                    ("summary.json","best.json","latest.json","generations.jsonl"))
                or path.is_relative_to(root/"candidates") and name in ("publication.json","score.json","receipt.json"))
    try:
        with zipfile.ZipFile(pending,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as output:
            for path in sorted(root.rglob("*")):
                if path.is_file() and include(path):
                    output.write(path,path.relative_to(root))
        pending.replace(archive)
    finally:
        pending.unlink(missing_ok=True)
    return archive


class SessionCampaign(campaign.Campaign):
    def __init__(self,args):
        self.plan=json.loads(PLAN.read_text())
        super().__init__(args)
        self.starting=self.plan["primary"]
        self.portfolio=policy.Progressive(self.starting)
        self.derivation=None

    def initialise(self):
        super().initialise()
        if not self.args.prior or self.args.prior_sha256!=self.plan["source_report_sha256"]:
            raise ValueError("A pinned Session 1 committed output is required")
        for name,identity in self.plan["input_candidates"].items():
            if self.previous[name]["receipt"]["native_sha256"]!=identity:
                raise ValueError(f"Prior verified lineage mismatch for {name}")
        derived=self.plan.get("derived")
        if derived:
            parent=self.previous[policy.CONTEXT]
            state=blend.make_state(self.args.base,parent["native"],parent["receipt"]["native_sha256"])
            fingerprint=blend.tensor_digest(state)
            if fingerprint==derived["tensor_sha256"]:
                destination=campaign.ROOT/".s2-derived-native.pt"
                checkpoint.atomic_torch(destination,{"model":state,"model_config":checkpoint.MODEL_CONFIG,
                    "base_sha256":campaign.CHECKPOINT_SHA256,"step":parent["receipt"]["successful"],
                    "context_profile":{"trained_positions":2048,"rope":"pi"},"derivation":derived})
                digest=file_sha256(destination)
                self.previous[self.starting]={"name":self.starting,"length":2048,
                    "receipt":{**parent["receipt"],"native_sha256":digest},"native":str(destination)}
                self.derivation={**derived,"native_sha256":digest,"parent_sha256":parent["receipt"]["native_sha256"]}
            else:
                self.note("optional_interpolation_unavailable",reason="Runtime tensor fingerprint differs from reference",
                          reference=derived["tensor_sha256"],observed=fingerprint,selected=policy.CONTEXT)
                self.starting=self.portfolio.primary=policy.CONTEXT
        self.note("session2_strategy",primary=self.starting,long_parent=policy.CONTEXT,
                  derivation=self.derivation,
                  optimizer="fresh for each new recipe; exact retry only inside the same run",
                  session1_update_seconds=policy.PROFILE_BUDGETS)

    def launch(self,trial,gpu,config,seconds,preflight=False,existing=None,start=None,applied_limit=0):
        if preflight:
            shape=config["length"]
            mode=config["mode"]
            mix="s2-context" if shape>2048 else "s2-skills" if mode=="full" else "s2-dialogue"
            predecessor=policy.CONTEXT if shape>2048 else self.starting
            start=self.previous[predecessor]
            config={**config,"mix":mix,"anchor":.75,"replay_ce":.025,"legacy_percent":0}
        return super().launch(trial,gpu,config,seconds,preflight,existing,start,applied_limit)

    def process_due(self,gpu,job):
        previous_len=len(self.history)
        super().process_due(gpu,job)
        if len(self.history)>previous_len:
            self.portfolio.finished.add(job["label"])

    def preserve(self,job):
        if not (job["directory"]/"best.json").is_file():
            return None
        record,folder=self.same_boundary(job,"best.json")
        if not record["score"] or "new_short_usable" not in record["score"]:
            return None
        label=job["label"]
        length=job["config"].get("length",2048)
        item={"name":label,"length":length,"receipt":record,"relative_dir":"candidates/"+label,
              "parent":job["trial"].parent}
        varied=[x for x in self.candidate if x["name"]!=label]+[item]
        short=[x for x in varied if x["length"]==2048]
        context=[x for x in varied if x["length"]>2048]
        retain=[]
        if short:
            retain.append(max(short,key=lambda x:policy.quality(x["receipt"]["score"])))
        if context:
            retain.append(max(context,key=policy.context_quality))
        pins={active["start"]["name"] for active in self.active.values() if active["start"]}
        if item not in retain:
            return None
        target=self.out/item["relative_dir"]
        with tempfile.TemporaryDirectory(prefix=".publish-",dir=self.candidates) as temporary:
            staged=Path(temporary)/"payload"
            shutil.copytree(folder,staged,copy_function=link_or_copy)
            for name,field in (("native.pt","native_sha256"),("recovery.pt","recovery_sha256")):
                verify_sha256(staged/name,record[field])
            checkpoint.atomic_json(staged/"publication.json",{"record":record,"matching_boundary":True})
            staged.rename(target)
        item["native"]=str(target/"native.pt")
        retained=retain+[old for old in self.candidate if old not in retain and old["name"] in pins]
        for old in self.candidate:
            if old not in retained:
                shutil.rmtree(self.out/old["relative_dir"])
        self.candidate=retained
        self.note("preserved_matched_boundary",candidate=label,record=record["boundary"],successful=record["successful"],
                  length=length,native_sha256=record["native_sha256"],recovery_sha256=record["recovery_sha256"])
        return item

    def confirm(self):
        # Children have exited. Reduce temporary parent pins before expensive scoring.
        short=[x for x in self.candidate if x["length"]==2048]
        long=[x for x in self.candidate if x["length"]>2048]
        kept=([max(short,key=lambda x:policy.quality(x["receipt"]["score"]))] if short else [])
        if long:
            kept.append(max(long,key=policy.context_quality))
        for item in self.candidate:
            if item not in kept:
                shutil.rmtree(self.out/item["relative_dir"])
        self.candidate=kept
        super().confirm()

    def report(self):
        super().report()
        summary=self.out/"session_report.json"
        report=campaign.read(summary)
        report.update(session="2",approved_input_report_sha256=self.plan["source_report_sha256"],
                      starting_checkpoint=self.starting,initialization_derivation=self.derivation,workdir_bytes=campaign.disk_bytes(self.out))
        checkpoint.atomic_json(summary,report)
        checkpoint.atomic_json(self.out/"lineage.json",{
            "parent_session_sha256":self.plan["source_report_sha256"],"parent_weights":self.plan["input_candidates"],
            "starting_checkpoint":self.starting,"initialization_derivation":self.derivation,"final_candidates":report["candidates"],
            "optimizer_note":"Fresh on a new curriculum or parent; exact on verified in-arm retries.",
        })
        try:
            result=compact_evidence(self.out)
            self.note("compact_evidence",file=result.name,bytes=result.stat().st_size,sha256=file_sha256(result))
        except OSError as exc:
            self.note("compact_evidence_failed",detail=str(exc))


def main():
    portfolio.stalled=policy.stalled
    campaign.Campaign=SessionCampaign
    campaign.OUTPUT_LIMIT=14_000_000_000
    return campaign.main()


if __name__=="__main__":
    raise SystemExit(1 if main()=="FAILURE" else 0)
