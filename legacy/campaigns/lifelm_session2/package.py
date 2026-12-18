"""Build the authenticated Session 2 notebook without repacking the model or dataset."""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import textwrap
from zipfile import ZipFile

from lifelm_campaign_v1.package import cell
from lifelm_v02_week_3.inference.load_model import file_sha256, verify_sha256

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
RELEASE=ROOT/"artifacts_v02/autonomous_session_2_20261210"
OLD=ROOT/"artifacts_v02/autonomous_campaign_v2_1_20261210/kaggle"
SOURCE_NOTEBOOK="LifeLM_v02_Autonomous_Campaign_V2_1_11h.ipynb"
SOURCE_ARCHIVE="LifeLM_v02_Autonomous_Campaign_V2_1_Private.zip"
NAME="LifeLM_v02_Autonomous_Session_2_11h.ipynb"
NOTEBOOK_PIN="1a32c995ce2f102430777164c3f2b9ea5ec424599a77da18577c36fb05d32291"
ARCHIVE_PIN="9809abbcc7f07091777741f98b6c56b775ea2e83fee237f83e9908ee0df90411"

def sha(value):
    return hashlib.sha256(value).hexdigest()

def b64(value):
    return base64.b64encode(value).decode()

def replace_once(source,before,after):
    if source.count(before)!=1:
        raise ValueError("The verified V2.1 contract cannot be safely patched")
    return source.replace(before,after,1)

def build(out,plan_path):
    out.mkdir(parents=True,exist_ok=True)
    verify_sha256(OLD/SOURCE_ARCHIVE,ARCHIVE_PIN)
    verify_sha256(OLD/SOURCE_NOTEBOOK,NOTEBOOK_PIN)
    old=json.loads((OLD/"release_receipt.json").read_text())
    if old["archive_sha256"]!=ARCHIVE_PIN or old["notebook_sha256"]!=NOTEBOOK_PIN:
        raise ValueError("V2.1 release identity mismatch")
    plan=json.loads(plan_path.read_text())
    prior=RELEASE/"receipts/committed_audit.json"
    audited=json.loads(prior.read_text())
    if (audited["v2_1_session_report_sha256"]!=plan["source_report_sha256"]
            or {k:v["publication"]["record"]["native_sha256"] for k,v in audited["checked"].items()}!=plan["input_candidates"]):
        raise ValueError("Session 2 plan disagrees with matched verified input candidates")
    audit=json.loads((RELEASE/"receipts/curriculum_audit.json").read_text())
    if audit["data_sha256"]!=file_sha256(HERE/"curriculum.py") or audit["exact_overlap_count"] or audit["sensitive_matches"]:
        raise ValueError("The Session 2 curriculum audit does not permit packaging")
    replacements={f"lifelm_session2/{name}.py":(HERE/f"{name}.py").read_bytes()
                  for name in ("__init__","campaign","worker","confirm","curriculum","policy","blend")}
    replacements["lifelm_session2/plan.json"]=plan_path.read_bytes()
    with ZipFile(OLD/SOURCE_ARCHIVE) as src:
        receipt_bytes=src.read("bundle_receipt.json")
        if sha(receipt_bytes)!=old["bundle_receipt_sha256"] or json.loads(receipt_bytes)!=old["payload_hashes"]:
            raise ValueError("The archived V2.1 member receipt disagrees")
        controller=src.read("lifelm_campaign_v2/campaign.py").decode()
    controller=replace_once(controller,'"lifelm_campaign_v2.train"','"lifelm_session2.worker"')
    controller=replace_once(controller,'"lifelm_campaign_v2.confirm"','"lifelm_session2.confirm"')
    replacements["lifelm_campaign_v2/campaign.py"]=controller.encode()
    inventory={**old["payload_hashes"],**{key:sha(blob) for key,blob in replacements.items()}}
    receipt=(json.dumps(inventory,sort_keys=True,indent=2)+"\n").encode()
    embedded=gzip.compress(json.dumps({k:b64(v) for k,v in replacements.items()},sort_keys=True,
                                     separators=(",",":")).encode(),mtime=0)
    original=json.loads((OLD/SOURCE_NOTEBOOK).read_text())
    mount,settings,launcher=["".join(item["source"]) for item in original["cells"] if item["cell_type"]=="code"]
    settings=replace_once(settings,"REMAINING_KAGGLE_GPU_HOURS = 29 + 23 / 60",
                          f'REMAINING_KAGGLE_GPU_HOURS = {plan["quota_hours"]}')
    pins={
        "SESSION2_PAYLOAD":b64(embedded),"SESSION2_PATCH_SHA":sha(embedded),
        "SESSION2_RECEIPT":b64(receipt),"SESSION2_RECEIPT_SHA":sha(receipt),
        "PRIOR_RUNTIME_SHA":old["bundle_receipt_sha256"],"DATASET_SHA":old["manifest_sha256"],
        "BASE_SHA":old["base_sha256"],"RUNTIME_MEMBERS":len(inventory),
        "SESSION1_REPORT_SHA":plan["source_report_sha256"],
    }
    settings+="\n"+"\n".join(f"{k} = {v!r}" for k,v in pins.items())
    launcher=replace_once(launcher,'PROJECT = Path("/tmp/lifelm-autonomous-v2-1")',
                          'PROJECT = Path("/tmp/lifelm-autonomous-session2")')
    launcher=replace_once(launcher,'OUT = WORK / "lifelm_autonomous_v2_1"','OUT = WORK / "lifelm_autonomous_session2"')
    launcher=replace_once(launcher,'    require(sha256(PROJECT / "data/authored_legacy.jsonl")',
           textwrap.indent(textwrap.dedent("""\
            proof = {**proof, **stage_session2(PROJECT, SESSION2_PAYLOAD, SESSION2_PATCH_SHA,
                SESSION2_RECEIPT, SESSION2_RECEIPT_SHA, PRIOR_RUNTIME_SHA, DATASET_SHA, BASE_SHA, RUNTIME_MEMBERS)}
            previous_output = locate_parent(INPUT, SESSION1_REPORT_SHA)
            print("PRIOR SESSION REPORT VERIFIED", SESSION1_REPORT_SHA, flush=True)
            """),"    ")+'    require(sha256(PROJECT / "data/authored_legacy.jsonl")')
    launcher=replace_once(launcher,'"lifelm_campaign_v2.campaign"','"lifelm_session2.campaign"')
    start=launcher.index("    if PRIOR_COMMITTED_OUTPUT:")
    end=launcher.index("    env =",start)
    launcher=launcher[:start]+'    command.extend(("--prior", str(previous_output), "--prior-sha256", SESSION1_REPORT_SHA))\n'+launcher[end:]
    launcher=launcher.replace("lifelm_v2_launcher","lifelm_s2_launcher").replace("lifelm_v2_input_verified","lifelm_s2_input_verified")
    launcher=launcher.replace("LifeLM Campaign V2 · FAILURE","LifeLM Session 2 · FAILURE")
    notebook={**original,"cells":[
        cell("markdown","""# LifeLM v0.2 · Autonomous Session 2

Attach the existing private **lifelm-v02-autonomous-campaign-v2** dataset and the committed output of **fine-tune-v2-1-11hr**. Select **GPU T4 ×2**, disable Internet and choose **Save & Run All**. Wait for **PREFLIGHT PASS** and **PRODUCTION TRAINING STARTED**. The notebook applies the authenticated code update in scratch. It never changes the previous outputs.
"""),
        cell("code",mount+"\n"+(HERE/"mount.py").read_text()),cell("code",settings),cell("code",launcher),
        cell("markdown","""## Retrieve the completed run

Download analysis_evidence.zip separately for metrics, selected generations and checkpoint identities. Keep the candidates and matching recovery files in the private committed output.
"""),
    ]}
    target=out/NAME
    target.write_text(json.dumps(notebook,indent=2)+"\n")
    report={"notebook":NAME,"notebook_sha256":file_sha256(target),"embedded_update_sha256":sha(embedded),
            "embedded_update_bytes":len(embedded),"runtime_receipt_sha256":sha(receipt),"runtime_members":len(inventory),
            "source_dataset_manifest_sha256":old["manifest_sha256"],"base_sha256":old["base_sha256"],
            "tokenizer_sha256":old["tokenizer_sha256"],"source_report_sha256":plan["source_report_sha256"],
            "prior_runtime_receipt_sha256":old["bundle_receipt_sha256"],"runtime_inventory":inventory,
            "plan":plan}
    (out/"release_receipt.json").write_text(json.dumps(report,indent=2)+"\n")
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--plan",type=Path,required=True)
    args=parser.parse_args()
    result=build(args.out,args.plan)
    print(json.dumps({k:v for k,v in result.items() if k not in ("runtime_inventory","plan")},indent=2))

if __name__=="__main__":
    main()
