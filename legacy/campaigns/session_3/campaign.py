"""Run the bounded Session 3 experiment and publish auditable local results."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import time
import traceback
import zipfile

import numpy as np
import torch
from tokenizers import Tokenizer

from lifelm_posttrain_v1.checkpoint import atomic_json, starting_weights
from lifelm_v02_week_3.inference.load_model import file_sha256
from .assets import PARENT_TENSOR, digest, read_json, validate_inputs
from .evaluate import evaluate_groups, frozen, retention
from .learning import Lane, pack, state_digest


def remaining_deadline(end):
    def check():
        if time.time() >= end:
            raise TimeoutError("Reached campaign wall-clock boundary")
    return check


def gain(candidate, parent, minimum, excess):
    a, b = candidate["summary"], parent["summary"]
    return (a["complete"] >= b["complete"] + minimum and a["exact"] > b["exact"]
            and a["known_false_unknown"] <= b["known_false_unknown"] + excess
            and a["missing_exact"] >= max(0, b["missing_exact"] - 2))


def order_score(result):
    s = result["summary"]
    return (s["complete"], s["exact"], -s["known_false_unknown"], s["missing_exact"])


def save_report(out, report):
    atomic_json(out / "session_report.json", report)
    lines = ["# LifeLM Session 3", "", f"Decision — {report['decision']}", "",
             f"Default weights — {report.get('default_checkpoint', 'fallback-native.pt')}", "",
             f"Generation — {report.get('generation', 'No final comparison available.')}", "",
             f"Frozen acceptance — {report.get('frozen_gate', 'unmeasured')}", "",
             f"Original-domain retention — {report.get('retention', 'unmeasured')}", "",
             "Read `session_report.json`, `decisions.jsonl` and `scores/` for evidence.",
             "The selection rule uses complete counterfactual groups and original-domain validation.",
             "The original frozen language rubric requires the recorded owner review for an experimental candidate.",
             "Recovery and native inference checkpoint paths and hashes are in the report and checksums.",
             ""]
    if report.get("generation_metrics"):
        metrics = report["generation_metrics"]
        lines += ["## Exact counterfactual results", "", "| Panel | Complete before | Complete after | Exact cases before | Exact cases after |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for name in ("confirm", "independent"):
            before, after = metrics["before"][name], metrics["after"][name]
            lines.append(f"| {name} | {before['complete']}/{before['groups']} | {after['complete']}/{after['groups']} | "
                         f"{before['exact']}/{before['answerable']} | {after['exact']}/{after['answerable']} |")
        lines.extend(["", "The row-level files include missing-record accuracy, false abstentions and every actual generated response.", ""])
    if report.get("reason"):
        lines.extend(["## Stop cause", "", report["reason"], ""])
    (out / "SESSION_REPORT.md").write_text("\n".join(lines))
    paths = sorted(p for p in out.rglob("*") if p.is_file() and not p.name.startswith(".")
                   and p.name not in {"analysis_evidence.zip", "SHA256SUMS"})
    with zipfile.ZipFile(out / "analysis_evidence.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            if path.suffix != ".pt":
                archive.write(path, path.relative_to(out))
    paths.append(out / "analysis_evidence.zip")
    (out / "SHA256SUMS").write_text("".join(f"{file_sha256(p)}  {p.relative_to(out).as_posix()}\n" for p in paths))
    with zipfile.ZipFile(out / "analysis_evidence.zip") as archive:
        if archive.testzip():
            raise ValueError("Analysis archive verification failed")
    print("SESSION_REPORT_READY", report["decision"], out, flush=True)


class Campaign:
    def __init__(self, args):
        self.args = args
        self.out = args.out
        self.cfg = read_json(args.config)
        self.cfg["runtime_code_sha256"] = args.code_sha
        self.manifest = validate_inputs(args.inputs, args.input_sha)
        self.task = read_json(args.inputs / "task.json")
        self.frozen = read_json(args.inputs / "frozen.json")
        self.replay = np.load(args.inputs / "replay.npy", mmap_mode="r", allow_pickle=False)
        self.started = args.wall_start or time.time()
        if args.quota_factor not in (1, 2) or args.minutes <= 0:
            raise ValueError("Invalid runtime budget")
        wall_minutes = args.minutes / args.quota_factor
        if not args.smoke and wall_minutes < self.cfg["minimum_run_minutes"]:
            raise ValueError("Too little clock time for exact preflight, evaluation and finalization")
        if args.smoke:
            self.cfg.update(groups_per_update=1, microbatch=4, milestones=[1, 2], extension=[])
            self.task["train"] = self.task["train"][:6]
            for name in ("dev", "confirm", "independent"):
                self.task[name] = self.task[name][:1]
        self.end = self.started + 60 * wall_minutes
        reserve = min(59, max(12, wall_minutes * .20)) if not args.smoke else 1
        self.check = remaining_deadline(self.end - reserve * 60)
        self.final_check = remaining_deadline(self.end - 5 * 60 if not args.smoke else self.end)
        self.out.mkdir(parents=True, exist_ok=False)
        (self.out / "scores").mkdir()
        (self.out / "checkpoints").mkdir()
        self.report = dict(format="lifelm-session3-report-v1", decision="preflight_pending",
                           input_sha256=args.input_sha, config_sha256=digest(self.cfg), controller_config=self.cfg,
                           protected_parent_tensor_sha256=PARENT_TENSOR, smoke=args.smoke,
                           quota_minutes=args.minutes, quota_factor=args.quota_factor, wall_minutes=wall_minutes,
                           reserve_minutes=reserve, default_checkpoint="fallback-native.pt", recoveries={})
        self.devices = [torch.device("cpu"), torch.device("cpu")] if args.smoke else [
            torch.device("cuda", index) for index in range(min(2, torch.cuda.device_count()))]
        minimum_free = 5 if args.smoke else 8
        if shutil.disk_usage(self.out).free < minimum_free * 1024 ** 3:
            raise OSError(f"Need {minimum_free} GiB free for active recovery and publication")
        if not self.devices:
            raise RuntimeError("GPU mode requires a visible CUDA accelerator")
        self.report["devices"] = [str(device) if device.type == "cpu" else
                                  {"device": str(device), "name": torch.cuda.get_device_name(device),
                                   "capability": list(torch.cuda.get_device_capability(device))}
                                  for device in self.devices]

    def log(self, **entry):
        with (self.out / "decisions.jsonl").open("a", buffering=1) as stream:
            stream.write(json.dumps({"elapsed_s": time.time() - self.started, **entry}, allow_nan=False) + "\n")

    def score(self, lane, split, name, check=None):
        check = check or self.check
        result = evaluate_groups(lane.model, lane.tokenizer, self.task[split], lane.device, check)
        atomic_json(self.out / "scores" / f"{name}-{split}.json", result)
        return result

    def save_recovery(self, lane, phase, selected=None):
        folder = self.out / "checkpoints"
        old = self.report["recoveries"].get(lane.name, {})
        slot = 0 if old.get("slot") != 0 else 1
        file = folder / f"{lane.name}-recovery-{slot}.pt"
        pin = lane.save(file, {"phase": phase, "selected": selected})
        return {"path": str(file.relative_to(self.out)), "sha256": pin, "slot": slot,
                "step": lane.step, "controller_phase": phase}

    def commit_recovery(self, entries):
        old = self.report["recoveries"]
        latest = old | entries
        atomic_json(self.out / "recovery-receipts.json", latest)
        self.report["recoveries"] = latest
        for name in entries.keys() & old.keys():
            (self.out / old[name]["path"]).unlink()

    def preflight(self, lane, original):
        self.check()
        row = self.task["train"][0][0]
        inputs, ids, labels, _, _ = pack(lane.tokenizer, [(row["prompt"], row["answer"])], lane.device)
        with torch.no_grad():
            lane.model.eval()
            sparse = lane.model.supervised_logits(inputs, ids)
            dense = lane.model(inputs, use_precomputed_rope=True).flatten(0, 1)[ids]
            torch.testing.assert_close(sparse, dense, atol=1e-4, rtol=1e-4)
            first = int(ids[0]) + 1
            prefill, _ = lane.model(inputs[:, :first], last_token_only=True, use_cache=True)
            torch.testing.assert_close(sparse[0], prefill[0, -1], atol=1e-4, rtol=1e-4)
            if labels[-1] != 0:
                raise ValueError("EOS target missing in preflight")
        began = time.monotonic()
        for _ in range(4):
            metric = lane.update()
            if metric["applied"]:
                break
        if not metric["applied"]:
            raise RuntimeError("No finite update in AMP preflight")
        old = original["lm_head.weight"]
        if torch.equal(old, lane.model.lm_head.weight.detach().cpu()):
            raise RuntimeError("Preflight failed to change model parameters")
        report = {"applied": True, "seconds": time.monotonic() - began, "metric": metric}
        if lane.device.type == "cuda":
            report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(lane.device)
        atomic_json(self.out / f"preflight-{lane.name}.json", report)
        print("PREFLIGHT_PASS", lane.name, report["seconds"], flush=True)

    def train_to(self, lane, target, phase):
        began = time.monotonic()
        with (self.out / f"updates-{lane.name}.jsonl").open("a", buffering=1) as stream:
            while lane.step < target:
                self.check()
                metric = lane.update()
                stream.write(json.dumps({**metric, "elapsed_s": time.time() - self.started}, allow_nan=False) + "\n")
                if lane.consecutive_skips >= 3 or lane.skips >= self.cfg["max_skips"]:
                    raise FloatingPointError(f"{lane.name} numerical stop at {lane.step}")
        return time.monotonic() - began

    def pair_boundary(self, lanes, target, phase):
        def work(lane):
            if lane.step < target:
                self.train_to(lane, target, phase)
            return lane.name
        if len({str(lane.device) for lane in lanes}) > 1:
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(work, lanes))
        else:
            for lane in lanes:
                work(lane)
        self.commit_recovery({lane.name: self.save_recovery(lane, phase) for lane in lanes})

    def load_resume(self, lanes):
        if self.args.resume_manifest:
            info = read_json(self.args.resume_manifest)
            if set(info) != {lane.name for lane in lanes}:
                raise ValueError("Resume requires both locked initial trajectories at one committed shared boundary")
            steps = set()
            for lane in lanes:
                receipt = info[lane.name]
                recover = self.args.resume_manifest.parent / receipt["path"]
                controller = lane.restore(recover, receipt["sha256"])
                if controller["phase"] != "screen":
                    raise ValueError("Only matched screen checkpoints are eligible for exact controller resume")
                steps.add(lane.step)
            if len(steps) != 1 or steps.pop() not in self.cfg["milestones"]:
                raise ValueError("Resume receipts do not represent one common screen boundary")

    def run(self):
        cfg, args = self.cfg, self.args
        parent_path = args.inputs / "parent.pt"
        state = starting_weights(parent_path, self.manifest["files"]["parent.pt"], allow_candidate=True)
        if state_digest(state) != PARENT_TENSOR:
            raise ValueError("Incorrect native fallback")
        if self.replay.dtype != np.dtype("<u2") or self.replay.shape != (3, 2048, 129):
            raise ValueError("Invalid replay layout")
        if int(np.max(self.replay)) >= 16384:
            raise ValueError("Replay token out of vocabulary")
        token = Tokenizer.from_file(str(args.inputs / "tokenizer.json"))
        shutil.copyfile(parent_path, self.out / "fallback-native.pt")
        if file_sha256(self.out / "fallback-native.pt") != self.manifest["files"]["parent.pt"]:
            raise ValueError("Fallback copy verification failed")
        self.report["fallback_sha256"] = self.manifest["files"]["parent.pt"]
        self.report["lineage"] = self.manifest["lineage"]
        atomic_json(self.out / "lineage.json", self.report["lineage"])
        names = ("direct", "evidence")
        def make(index):
            return Lane(names[index], self.devices[index % len(self.devices)], state, token,
                        self.task["train"], self.replay, cfg, args.input_sha)
        probes = []
        for index in range(2):
            trial = make(index)
            self.preflight(trial, state)
            probes.append(read_json(self.out / f"preflight-{trial.name}.json")["seconds"])
            del trial
        # Budget a full set of comparable boundaries from measured step speed.
        if not args.smoke and max(probes) * cfg["milestones"][0] + 180 > self.end - time.time() - self.report["reserve_minutes"] * 60:
            raise TimeoutError("Preflight timing leaves too little time for a matched evidence trial")
        lanes = [make(0), make(1)]
        base = lanes[0]
        parent_scores = {split: self.score(base, split, "before") for split in ("dev", "confirm", "independent")}
        if not args.smoke:
            parent_ret = retention(base.model, self.frozen, base.device, self.check)
            atomic_json(self.out / "scores" / "before-retention.json", parent_ret)
            if not parent_ret["passes"]:
                raise RuntimeError("Parent original-domain retention failed preflight on this runtime")
            original = frozen(base.model, token, self.frozen, base.device, self.check)
            atomic_json(self.out / "scores" / "before-frozen.json", original)
        self.load_resume(lanes)
        result_history = []
        finalist = None
        for step in cfg["milestones"]:
            if any(lane.step > step for lane in lanes):
                continue
            self.pair_boundary(lanes, step, "screen")
            scores = {lane.name: self.score(lane, "dev", f"{lane.name}-{step}") for lane in lanes}
            result_history.append((step, scores))
            self.log(event="matched_boundary", applied=step, metrics={name: score["summary"] for name, score in scores.items()})
            ranked = sorted(lanes, key=lambda lane: order_score(scores[lane.name]), reverse=True)
            best, other = ranked
            strongest = scores[best.name]
            enough = gain(strongest, parent_scores["dev"], cfg["dev_complete_gain"], cfg["max_extra_false_unknown"])
            margin = strongest["summary"]["complete"] - scores[other.name]["summary"]["complete"]
            if enough and margin >= cfg["matched_complete_gain"]:
                baseline_ret = retention(best.model, self.frozen, best.device, self.check)
                atomic_json(self.out / "scores" / f"{best.name}-{step}-retention.json", baseline_ret)
                if baseline_ret["passes"]:
                    finalist = best
                    break
        if not result_history:
            raise ValueError("No matched boundary scored")
        step, scores = result_history[-1]
        challenger = finalist or max(lanes, key=lambda lane: order_score(scores[lane.name]))
        best_dev = scores[challenger.name]
        self.report["screen_winner"] = finalist.name if finalist else None
        self.report["screen_step"] = step
        challenger_path = self.out / "challenger-native.pt"
        challenger_pin = challenger.native(challenger_path, self.report["recoveries"][challenger.name]["sha256"])
        expanded_recovery = None
        if finalist:
            self.log(event="extension_allowed", lane=finalist.name, start=step)
            for target in cfg["extension"]:
                try:
                    self.train_to(finalist, target, "extension")
                    expanded = self.score(finalist, "dev", f"{finalist.name}-{target}")
                    if order_score(expanded) <= order_score(best_dev):
                        self.log(event="extension_flat", step=target)
                        break
                    extended_ret = retention(finalist.model, self.frozen, finalist.device, self.check)
                    atomic_json(self.out / "scores" / f"{finalist.name}-{target}-retention.json", extended_ret)
                    if not extended_ret["passes"]:
                        self.log(event="extension_retention_stop", step=target)
                        break
                    pending = self.save_recovery(finalist, "extension", selected=finalist.name)
                    challenger_pin = challenger.native(challenger_path, pending["sha256"])
                    self.commit_recovery({finalist.name: pending})
                    expanded_recovery = pending
                    best_dev = expanded
                except TimeoutError:
                    self.log(event="extension_time_stop", step=finalist.step)
                    break
            challenger.model.load_state_dict(starting_weights(challenger_path, challenger_pin, allow_candidate=True), strict=True)
        self.report["challenger"] = {"path": challenger_path.name, "sha256": challenger_pin,
                                     "lane": challenger.name,
                                     "selected_boundary": expanded_recovery or self.report["recoveries"][challenger.name]}
        self.finish_comparison(challenger, lanes, parent_scores, bool(finalist))

    def finish_comparison(self, challenger, lanes, before, passed_dev):
        cfg = self.cfg
        # Compare the selected frozen endpoint once on each untouched evaluation split.
        after = {split: self.score(challenger, split, "after", self.final_check) for split in ("confirm", "independent")}
        matched = next(lane for lane in lanes if lane.name != challenger.name)
        comparison = self.score(matched, "confirm", "matched", self.final_check)
        control_margin = after["confirm"]["summary"]["complete"] - comparison["summary"]["complete"]
        generalizes = (passed_dev and control_margin >= cfg["matched_complete_gain"]
                       and gain(after["confirm"], before["confirm"], cfg["confirmation_complete_gain"],
                                cfg["max_extra_false_unknown"])
                       and gain(after["independent"], before["independent"], cfg["independent_complete_gain"],
                                cfg["max_extra_false_unknown"]))
        self.report["generation"] = ("Crossed confirmation and independent gates passed." if generalizes
                                     else "The independently checked grouped generation gates did not pass.")
        self.report["new_capability_gate"] = generalizes
        self.report["generation_metrics"] = {"before": {s: value["summary"] for s, value in before.items()},
                                             "after": {s: value["summary"] for s, value in after.items()},
                                             "matched_confirm": comparison["summary"]}
        self.report["confirmation_comparator"] = {"lane": matched.name, "step": matched.step,
                                                   "same_dose": matched.step == self.report["challenger"]["selected_boundary"]["step"]}
        if self.args.smoke:
            saved = self.out / self.report["recoveries"][challenger.name]["path"]
            # Exercise the actual safe loader against the recovery produced above.
            original = starting_weights(self.args.inputs / "parent.pt", self.manifest["files"]["parent.pt"], True)
            lane = Lane(challenger.name, challenger.device, original, challenger.tokenizer,
                        self.task["train"], self.replay, cfg, self.args.input_sha)
            lane.restore(saved, self.report["recoveries"][challenger.name]["sha256"])
            control = challenger.update()
            resumed = lane.update()
            if control != resumed or not all(torch.equal(value, lane.model.state_dict()[key])
                                              for key, value in challenger.model.state_dict().items()):
                raise RuntimeError("Recovered continuation differs")
            self.report["decision"] = "verified_cpu_smoke"
            self.report["smoke_checks"] = ["one-step gradients and updates", "sparse/dense and KV parity",
                                           "candidate round-trip", "recovery next-update equality",
                                           "matched workflow and group generation"]
            return
        ret = retention(challenger.model, self.frozen, challenger.device, self.final_check)
        selected_pin = self.report["challenger"]["sha256"]
        ret["checkpoint_sha256"] = selected_pin
        atomic_json(self.out / "scores" / "after-retention.json", ret)
        self.report["retention"] = "pass" if ret["passes"] else "fail"
        candidate_frozen = frozen(challenger.model, challenger.tokenizer, self.frozen, challenger.device, self.final_check)
        candidate_frozen["checkpoint_sha256"] = selected_pin
        candidate_frozen["review_template"]["checkpoint_sha256"] = selected_pin
        atomic_json(self.out / "scores" / "after-frozen.json", candidate_frozen)
        self.report["frozen_gate"] = candidate_frozen["summary"]
        self.report["decision"] = ("research_gain_pending_frozen_rubric" if generalizes and ret["passes"]
                                   else "fallback_retained")
        self.report["select_after_manual_frozen_gate"] = bool(generalizes and ret["passes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--input-sha", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--code-sha", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=499)
    parser.add_argument("--quota-factor", type=int, default=1, choices=(1, 2))
    parser.add_argument("--wall-start", type=float)
    parser.add_argument("--resume-manifest", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    campaign = Campaign(args)
    try:
        campaign.run()
    except (TimeoutError, FloatingPointError) as error:
        campaign.log(event="controlled_stop", error=str(error))
        campaign.report.update(decision="fallback_retained_early_stop", reason=str(error))
    except Exception as error:
        campaign.log(event="failure", error=repr(error))
        campaign.report.update(decision="failure", reason=repr(error))
        traceback.print_exc()
        raise
    finally:
        save_report(campaign.out, campaign.report)


if __name__ == "__main__":
    main()
