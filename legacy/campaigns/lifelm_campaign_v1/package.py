"""Create and authenticate the standalone private Kaggle input and notebook."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lifelm_v02_week_3.inference.load_model import CHECKPOINT_SHA256, TOKENIZER_SHA256, file_sha256, verify_sha256

ROOT = Path(__file__).resolve().parents[1]
ZIP_NAME = "LifeLM_v02_Autonomous_Campaign_v1_Private.zip"
NOTEBOOK_NAME = "LifeLM_v02_Autonomous_Session_1.ipynb"


def contents(data, base):
    verify_sha256(base, CHECKPOINT_SHA256)
    tokenizer = ROOT / "lifelm_v02_week_3/data/bpe_16k/tokenizer.json"
    verify_sha256(tokenizer, TOKENIZER_SHA256)
    manifest = data / "manifest.json"
    data_spec = json.loads(manifest.read_text())
    if (data_spec["privacy"]["raw_pretraining_streams_included"] or data_spec["privacy"]["sealed_evaluation_included"]
            or data_spec["privacy"]["replay_source"] != "original project-authored prose"):
        raise ValueError("Campaign privacy receipt did not permit packaging")
    mapping = {"weights/best_model.pt": base, "data/manifest.json": manifest,
               str(tokenizer.relative_to(ROOT)): tokenizer}
    for name, entry in data_spec["files"].items():
        path = data / name
        verify_sha256(path, entry["sha256"])
        mapping[f"data/{name}"] = path
    for directory in ("lifelm_campaign_v1", "lifelm_posttrain_v1", "lifelm_v02_week_3/inference"):
        for path in sorted((ROOT / directory).glob("*.py")):
            if not path.name.startswith("test_"):
                mapping[str(path.relative_to(ROOT))] = path
    week = ROOT / "lifelm_v02_week_3"
    for name in ("__init__.py", "train_sft.py", "transformer.py"):
        path = week / name
        mapping[str(path.relative_to(ROOT))] = path
    return mapping


def archive(out, mapping):
    hashes = {name: file_sha256(path) for name, path in mapping.items()}
    receipt = (json.dumps(hashes, indent=2, sort_keys=True) + "\n").encode()
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream, ZipFile(stream, "w", ZIP_DEFLATED, compresslevel=3) as target:
            for name, path in sorted(mapping.items()):
                target.write(path, name)
            target.writestr("bundle_receipt.json", receipt)
        with ZipFile(out) as check:
            if (check.read("bundle_receipt.json") != receipt or len(check.namelist()) != len(hashes)+1
                    or set(check.namelist()) != hashes.keys() | {"bundle_receipt.json"}):
                raise ValueError("Bundle inventory mismatch")
            for name, digest in hashes.items():
                with check.open(name) as payload:
                    if hashlib.file_digest(payload, "sha256").hexdigest() != digest:
                        raise ValueError(f"Bundle roundtrip mismatch for {name}")
    except BaseException:
        out.unlink(missing_ok=True)
        raise
    return {"archive_sha256": file_sha256(out), "bytes": out.stat().st_size,
            "bundle_receipt_sha256": hashlib.sha256(receipt).hexdigest(), "manifest_sha256": hashes["data/manifest.json"],
            "base_sha256": hashes["weights/best_model.pt"], "tokenizer_sha256": TOKENIZER_SHA256,
            "members": len(hashes), "payload_hashes": hashes}


def cell(kind, text):
    value = {"cell_type": kind, "metadata": {}, "source": text.strip().splitlines(keepends=True)}
    if kind == "code":
        compile(text.strip(), "<notebook cell>", "exec")
        value.update(execution_count=None, outputs=[])
    return value


def notebook(package, out):
    identity = (
        f"PINNED_ZIP = {package['archive_sha256']!r}\n"
        f"PINNED_RECEIPT = {package['bundle_receipt_sha256']!r}\n"
        f"PINNED_MANIFEST = {package['manifest_sha256']!r}\n"
        f"PINNED_BASE = {package['base_sha256']!r}\n"
        f"EXPECTED_MEMBERS = {package['members']}\n"
        f"ZIP_NAME = {ZIP_NAME!r}\n"
    )
    cells = [
        cell("markdown", """
# LifeLM v0.2 autonomous campaign · session 1

Attach the **autonomous-campaign ZIP** privately, keep Internet disabled, select **GPU T4 ×2** and use **Save & Run All**. The old v1 training ZIP is held for local research and is not the campaign input.
The runner performs both preflights, executes the experiment portfolio and releases a shortlist without intermediate input.
Read `lifelm_autonomous_v1/SESSION_REPORT.md` after the committed session finishes.
"""),
        cell("code", (ROOT / "lifelm_campaign_v1/deployment.py").read_text()),
        cell("code", '''
import subprocess
import sys
import time
import traceback

NOTEBOOK_START = time.monotonic()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
PROJECT = Path("/tmp/lifelm-autonomous-v1")
OUT = WORK / "lifelm_autonomous_v1"

# Only session-level settings. Defaults run session one.
SESSION_HOURS = 11.0
AVAILABLE_BILLED_HOURS = 26.5  # Conservative default from the reported ~27-hour balance.
BILLED_HOURS_PER_NOTEBOOK_HOUR = 2  # Change only after account-specific measurement.
BUNDLE_INPUT = None  # Optional exact ZIP or extracted mount path.
PREVIOUS_OUTPUT = None  # Optional attached prior committed output folder.
LATER_PLAN = None  # Optional prepared, private follow-up plan.
LATER_PLAN_SHA256 = None
''' + "\n" + identity),
        cell("code", '''
OUT.parent.mkdir(parents=True, exist_ok=True)
try:
    staged = stage_bundle(INPUT, PROJECT, ZIP_NAME, PINNED_ZIP, PINNED_RECEIPT,
                          PINNED_MANIFEST, PINNED_BASE, EXPECTED_MEMBERS, BUNDLE_INPUT)
    args = [sys.executable, "-B", "-m", "lifelm_campaign_v1.campaign",
            "--hours", str(SESSION_HOURS), "--quota-hours", str(AVAILABLE_BILLED_HOURS),
            "--charge-factor", str(BILLED_HOURS_PER_NOTEBOOK_HOUR),
            "--manifest", str(PROJECT / "data/manifest.json"), "--manifest-sha256", PINNED_MANIFEST,
            "--tokenizer", str(PROJECT / "lifelm_v02_week_3/data/bpe_16k/tokenizer.json"),
            "--base", str(PROJECT / "weights/best_model.pt"), "--out", str(OUT)]
    if PREVIOUS_OUTPUT:
        prior = Path(PREVIOUS_OUTPUT).resolve()
        require(prior.is_relative_to(INPUT.resolve()), "Prior output must be a private mounted input")
        args += ["--prior", str(prior)]
    if LATER_PLAN:
        plan = Path(LATER_PLAN).resolve()
        require(plan.is_relative_to(INPUT.resolve()) and sha256(plan) == LATER_PLAN_SHA256,
                "Follow-up plan digest or mount is invalid")
        args += ["--plan", str(plan)]
    args += ["--spent-seconds", str(time.monotonic()-NOTEBOOK_START)]
    receipt = WORK / "lifelm_autonomous_v1_input.json"
    receipt.write_text(json.dumps(staged, indent=2))
    print(staged, flush=True)
    with (WORK / "lifelm_autonomous_v1_launcher.log").open("w", buffering=1) as stream:
        with subprocess.Popen(args, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
            returncode = process.wait()
    print("Launcher exit", returncode, flush=True)
except Exception:
    (WORK / "lifelm_autonomous_v1_launcher_error.log").write_text(traceback.format_exc())
finally:
    if not (OUT / "session_report.json").is_file():
        OUT.mkdir(exist_ok=True)
        (OUT / "session_report.json").write_text(json.dumps({"status": "FAILURE", "candidates": [],
                                                           "reason": "Campaign stopped before it could finalize."}, indent=2))
        if not (OUT / "preflight_status.json").exists():
            (OUT / "preflight_status.json").write_text(json.dumps({"status": "FAIL", "reason": "Required verification incomplete"}))
        (OUT / "SESSION_REPORT.md").write_text("# LifeLM autonomous campaign · FAILURE\\n\\nSee the launcher diagnostics.\\n")
    print("CAMPAIGN", json.loads((OUT / "session_report.json").read_text())["status"], flush=True)
'''),
        cell("markdown", """
## Retrieve the committed output

Use `SESSION_REPORT.md`, `session_report.json` and the candidate sidecars for analysis. Keep the qualifying native exports and the recovery directory private.
The notebook's automatic screens use new authored data. The original frozen development and retention gates run separately in the project workspace.
"""),
    ]
    document = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                             "name": "python3"}},
                "nbformat": 4, "nbformat_minor": 4}
    out.write_text(json.dumps(document, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    receipt = archive(args.out / ZIP_NAME, contents(args.data, args.base))
    notebook(receipt, args.out / NOTEBOOK_NAME)
    receipt["notebook_sha256"] = file_sha256(args.out / NOTEBOOK_NAME)
    (args.out / "release_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k:v for k,v in receipt.items() if k != "payload_hashes"}, indent=2))


if __name__ == "__main__":
    main()
