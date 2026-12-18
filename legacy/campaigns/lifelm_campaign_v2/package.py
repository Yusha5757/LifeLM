"""Build the verified, offline V2 notebook and its private mounted ZIP."""

import argparse
import base64
import gzip
import json
from pathlib import Path

from lifelm_campaign_v1.package import archive,cell
from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256,TOKENIZER_SHA256,file_sha256,verify_sha256

ROOT=Path(__file__).resolve().parents[1]
PRIOR=ROOT/"artifacts_v02/autonomous_campaign_v2_20261210"
RELEASE=ROOT/"artifacts_v02/autonomous_campaign_v2_1_20261210"
OLD_ZIP="LifeLM_v02_Autonomous_Campaign_V2_Private.zip"
ZIP="LifeLM_v02_Autonomous_Campaign_V2_1_Private.zip"
NOTEBOOK="LifeLM_v02_Autonomous_Campaign_V2_1_11h.ipynb"
OLD_ARCHIVE_SHA="aa07b53e7247ff44386c9a28229a7ccbfdb0dc22c9d13846d0cd137dce73f43d"
OLD_NOTEBOOK_SHA="c321c66ac978d895b69017b0bd27cea6cd73eb81a1160d53bca1b6f9ee1db39d"
CHANGED=frozenset(f"lifelm_campaign_v2/{name}.py" for name in ("evaluation","train","confirm","campaign","portfolio"))


def members(base,manifest_path):
    audit=json.loads((PRIOR/"receipts/data_audit.json").read_text())
    if audit["sealed_test_accessed"] or audit["raw_corpus_included"] or any(
            audit[key] for key in ("exact_collisions","near_overlap","pattern_hits")):
        raise ValueError("Local data audit failed packaging gate")
    generator=ROOT/"lifelm_campaign_v2/data.py"
    verify_sha256(generator,audit["generator_sha256"])
    verify_sha256(base,CHECKPOINT_SHA256)
    tokenizer=ROOT/"lifelm_v02_week_3/data/bpe_16k/tokenizer.json"
    verify_sha256(tokenizer,TOKENIZER_SHA256)
    source=PRIOR/"data/authored_legacy.jsonl"
    verify_sha256(source,audit["legacy_sha256"])
    payload={"weights/best_model.pt":base,"data/manifest.json":manifest_path,"data/authored_legacy.jsonl":source,
             str(tokenizer.relative_to(ROOT)):tokenizer}
    modules={
        "lifelm_campaign_v2": ("__init__","data","learning","evaluation","train","portfolio","campaign","confirm"),
        "lifelm_posttrain_v1": ("__init__","objectives","data","checkpoint"),
        "lifelm_v02_week_3": ("__init__","transformer","train_sft"),
        "lifelm_v02_week_3/inference": ("load_model","context","prompting"),
    }
    for package,names in modules.items():
        for name in names:
            path=f"{package}/{name}.py"
            payload[path]=ROOT/path
    return payload


def notebook(receipt,prior,delta,receipt_bytes,out):
    mount=ROOT/"lifelm_campaign_v1/deployment.py"
    stage=Path(__file__).with_name("release_mount.py").read_text()
    pins={}
    for label,name,record in (("ORIGINAL",OLD_ZIP,prior),("CORRECTED",ZIP,receipt)):
        pins[label]=(name,record["archive_sha256"],record["bundle_receipt_sha256"],record["manifest_sha256"],
                     record["base_sha256"],record["members"])
    pin=("RELEASE_INPUTS = "+repr(pins)
         +"\nCORRECTED_RECEIPT_B64 = "+repr(base64.b64encode(receipt_bytes).decode())
         +"\nPATCH_B64 = "+repr(base64.b64encode(delta).decode())
         +"\nPATCH_SHA256 = "+repr(receipt["embedded_update_sha256"])
         +"\nPINNED_LEGACY = "+repr(receipt["payload_hashes"]["data/authored_legacy.jsonl"]))
    cells=[
        cell("markdown","""
# LifeLM v0.2 · Autonomous Campaign V2.1

Attach your existing private V2 dataset, or the complete V2.1 ZIP. This notebook carries the authenticated code update for V2 inputs. Select T4 ×2, turn Internet off and use **Save & Run All**. Wait for **PREFLIGHT PASS** and **PRODUCTION TRAINING STARTED** before closing your laptop.

The settings cell below contains the measured quota charge assumption and eleven-hour target. All model selection within this session uses new authored development cases. Results on the existing frozen gate remain pending local review.
"""),
        cell("code",mount.read_text().replace("Set BUNDLE_INPUT", "Set ATTACHED_BUNDLE")+"\n"+stage),
        cell("code",'''
import os
import subprocess
import sys
import time
import traceback

LAUNCH_STARTED = time.monotonic()
SESSION_HOURS = 11.0
REMAINING_KAGGLE_GPU_HOURS = 29 + 23 / 60
BILLING_HOURS_PER_NOTEBOOK_HOUR = 1
ATTACHED_BUNDLE = None  # Optional absolute mount when several versions are attached.
PRIOR_COMMITTED_OUTPUT = None  # Optional verified candidate directory for a later session.
PRIOR_SESSION_REPORT_SHA256 = None  # Pin the digest from the original committed output if reusing it.
'''
             +"\n"+pin),cell("code",'''
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
PROJECT = Path("/tmp/lifelm-autonomous-v2-1")
OUT = WORK / "lifelm_autonomous_v2_1"
WORK.mkdir(parents=True, exist_ok=True)

try:
    proof = stage_release(INPUT, PROJECT, RELEASE_INPUTS, CORRECTED_RECEIPT_B64,
                          PATCH_B64, PATCH_SHA256, ATTACHED_BUNDLE)
    require(sha256(PROJECT / "data/authored_legacy.jsonl") == PINNED_LEGACY, "Legacy data identity mismatch")
    manifest = json.loads((PROJECT / "data/manifest.json").read_text())
    source = manifest["source"]
    require(source["generator_sha256"] == sha256(PROJECT / "lifelm_campaign_v2/data.py")
            and not source["raw_corpus_included"] and not source["sealed_test_accessed"],
            "Dataset provenance or generator identity failed")
    (WORK / "lifelm_v2_input_verified.json").write_text(json.dumps(proof, indent=2))
    print("BUNDLE VERIFIED", proof, flush=True)
    command = [sys.executable, "-B", "-m", "lifelm_campaign_v2.campaign",
               "--base", str(PROJECT / "weights/best_model.pt"),
               "--tokenizer", str(PROJECT / "lifelm_v02_week_3/data/bpe_16k/tokenizer.json"),
               "--legacy", str(PROJECT / "data/authored_legacy.jsonl"), "--legacy-sha256", PINNED_LEGACY,
               "--out", str(OUT), "--hours", str(SESSION_HOURS), "--quota", str(REMAINING_KAGGLE_GPU_HOURS),
               "--charge", str(BILLING_HOURS_PER_NOTEBOOK_HOUR), "--setup", str(time.monotonic()-LAUNCH_STARTED)]
    if PRIOR_COMMITTED_OUTPUT:
        prior = Path(PRIOR_COMMITTED_OUTPUT).resolve(strict=True)
        require(prior.is_relative_to(INPUT.resolve()), "Previous output must be a private attached input")
        require(isinstance(PRIOR_SESSION_REPORT_SHA256, str)
                and re.fullmatch(r"[0-9a-f]{64}", PRIOR_SESSION_REPORT_SHA256),
                "Supply the original session_report.json SHA-256 for the private prior output")
        command.extend(("--prior", str(prior), "--prior-sha256", PRIOR_SESSION_REPORT_SHA256))
    env = {**os.environ, "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2"}
    with (WORK / "lifelm_v2_launcher.log").open("w", buffering=1) as diary:
        with subprocess.Popen(command, cwd=PROJECT, text=True, bufsize=1, env=env,
                              stdout=diary, stderr=subprocess.STDOUT) as worker:
            last = ""
            preflight_announced = False
            production_announced = False
            while worker.poll() is None:
                time.sleep(3)
                status = OUT / "preflight_status.json"
                if status.is_file() and not preflight_announced:
                    checked = json.loads(status.read_text())
                    print("PREFLIGHT", checked["status"], checked.get("profiles", {}), flush=True)
                    preflight_announced = True
                started = OUT / "production_started.json"
                if started.is_file() and not production_announced:
                    print("PRODUCTION TRAINING STARTED", json.loads(started.read_text()), flush=True)
                    production_announced = True
                # Preserve every event in a file, without echoing full logs into notebook metadata.
                with (WORK / "lifelm_v2_launcher.log").open("rb") as snapshot:
                    end = snapshot.seek(0, os.SEEK_END)
                    snapshot.seek(max(0, end - 32768))
                    tail = snapshot.read().decode("utf-8", errors="replace").splitlines()[-1:]
                if tail and tail[0] != last:
                    print(tail[0], flush=True)
                    last = tail[0]
            code = worker.wait()
    print("Campaign process exit code", code, flush=True)
except Exception:
    (WORK / "lifelm_v2_launcher_error.log").write_text(traceback.format_exc())
finally:
    OUT.mkdir(exist_ok=True)
    if not (OUT / "session_report.json").is_file():
        (OUT / "session_report.json").write_text(json.dumps({"status": "FAILURE", "quality_status": "UNVERIFIED",
            "candidates": [], "reason": "Launcher or worker stopped before producing the final report"}, indent=2))
        (OUT / "SESSION_REPORT.md").write_text("# LifeLM Campaign V2 · FAILURE\\n\\nSee launcher and preflight logs.\\n")
    if not (OUT / "preflight_status.json").is_file():
        (OUT / "preflight_status.json").write_text(json.dumps({"status": "FAIL", "reason": "Preflight did not finish"}))
    if not locals().get("preflight_announced", False):
        print("PREFLIGHT", json.loads((OUT / "preflight_status.json").read_text())["status"], flush=True)
    print("CAMPAIGN", json.loads((OUT / "session_report.json").read_text())["status"], flush=True)
'''),cell("markdown","""
## Retrieve the completed report

Send SESSION_REPORT.md, session_report.json, preflight_status.json, confirmation.json when present, and decisions.jsonl. Keep the private candidates directory in the committed output for later use. Final model quality still requires the frozen evaluation.
""")]
    result={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
            "nbformat":4,"nbformat_minor":4}
    out.write_text(json.dumps(result,indent=2)+"\n")


def main():
    from zipfile import ZipFile

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    original=PRIOR/"kaggle"
    verify_sha256(original/OLD_ZIP,OLD_ARCHIVE_SHA)
    verify_sha256(original/"LifeLM_v02_Autonomous_Campaign_V2_11h.ipynb",OLD_NOTEBOOK_SHA)
    prior=json.loads((original/"release_receipt.json").read_text())
    with ZipFile(original/OLD_ZIP) as archive_v2:
        raw=archive_v2.read("bundle_receipt.json")
    from hashlib import sha256
    if json.loads(raw)!=prior["payload_hashes"] or sha256(raw).hexdigest()!=prior["bundle_receipt_sha256"]:
        raise ValueError("Existing V2 release receipt does not authenticate")
    if prior["archive_sha256"]!=OLD_ARCHIVE_SHA or prior["notebook_sha256"]!=OLD_NOTEBOOK_SHA:
        raise ValueError("Unexpected V2 release identity")
    manifest=PRIOR/"data/manifest.json"
    verify_sha256(manifest,prior["manifest_sha256"])
    payload=members(args.base,manifest)
    actual={name:file_sha256(path) for name,path in payload.items()}
    if set(actual)!=set(prior["payload_hashes"]) or {name for name in actual if actual[name]!=prior["payload_hashes"][name]}!=CHANGED:
        raise ValueError("V2.1 must change only the reviewed campaign code files")
    patch={name:base64.b64encode(payload[name].read_bytes()).decode() for name in sorted(CHANGED)}
    delta=gzip.compress(json.dumps(patch,sort_keys=True,separators=(",",":")).encode(),mtime=0)
    result=archive(args.out/ZIP,payload)
    result.update(release="V2.1",embedded_update_sha256=sha256(delta).hexdigest(),embedded_update_bytes=len(delta),
                  original_dataset_zip_sha256=OLD_ARCHIVE_SHA,original_dataset_receipt_sha256=prior["bundle_receipt_sha256"])
    with ZipFile(args.out/ZIP) as built:
        corrected_receipt=built.read("bundle_receipt.json")
    notebook(result,prior,delta,corrected_receipt,args.out/NOTEBOOK)
    result["notebook_sha256"]=file_sha256(args.out/NOTEBOOK)
    (args.out/"release_receipt.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="payload_hashes"},indent=2))


if __name__=="__main__":
    main()
