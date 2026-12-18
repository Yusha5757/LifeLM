"""LifeLM supplementary campaign entry point for the isolated Kaggle runtime."""
import argparse
from collections import defaultdict
import hashlib
from itertools import islice
import json
from pathlib import Path
import time
import tempfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from campaign.assets import stable_id
from campaign.store import Store, atomic, exclusive, read_json, write_json
from campaign.telemetry import Monitor, inventory

from . import benchmarks, design, summary
from .assets import Models
from .evidence import Prior, audit, safe, sha_file
from .schedule import Budget, Feed, RollingScheduler
from .worker import process_main

RULES = {"min_improvement":"paired utility lower 95% bound > 0",
         "multiplicity":"Holm familywise p<=0.05, paired sign-flip",
         "robustness":"nonnegative paired changes for each seed and degeneration change <= 0.02"}


class Adaptive:
    def __init__(self, store, configs, models, banks, old, reuse, budget):
        self.store = store
        self.budget = budget
        self.configs = configs
        self.models, self.banks, self.old, self.reuse = models,banks,old,reuse
        self.dev = design.generation_cases("dev-a",96)
        self.refinement = design.generation_cases("dev-b",128)
        self.held_out = design.generation_cases("confirm",144)
        self.dev_seeds = design.SEEDS[:2]
        self.locks = store.root/"manifests"
        self.stage = "search_dev_a"
        self.selection = None
        self.waves = None
        self.last_done_probe = None
        write_json(self.locks/"FRESH_CONFIRMATION_PROTOCOL.json",
                   {"item_ids":[r["id"] for r in self.held_out],"items_sha256":stable_id(self.held_out),
                    "seeds":list(design.SEEDS),"rules":RULES,"accessible_to_dev_jobs":False})
        add_reuse(self.reuse,self.old,self.banks,0,1)

    def freeze(self, name, value):
        path = self.locks / name
        if path.exists():
            pinned = read_json(path)
            if pinned != value:
                raise ValueError(f"Run lock changed on resume: {name}")
            return pinned
        write_json(path,value)
        return value

    def done(self, feed, category):
        revision = (category,len(self.store.index),len(feed.known))
        if self.last_done_probe == revision:
            return False
        self.last_done_probe = revision
        ids = [j for j,(c,_) in feed.known.items() if c == category]
        return ids and all(j in self.store.index for j in ids)

    def advance(self, feed, required):
        if self.stage == "search_dev_a" and self.done(feed,self.stage):
            cached = self.locks/"REFINEMENT_LOCK.json"
            if cached.exists():
                lock = read_json(cached)
            else:
                ranked = summary.ranking(self.store,self.stage,self.dev,self.dev_seeds,self.configs)
                tops = [r["config"] for r in ranked[:6]]
                neighbors = design.refine(tops,{stable_id(c) for c in self.configs})
                ordered = list({stable_id(x):x for x in [design.BASELINE,*tops[:2],*neighbors,*tops[2:]]}.values())
                required_cost = sum(self.budget.estimate(j) for j in feed.todo if j["tier"] < 4)
                confirm_cost = sum(self.budget.estimate(j) for j in design.gen_jobs(
                    self.held_out,ordered[:5],"search_confirmation",design.SEEDS,tier=0))
                gross = 2*self.budget.remaining()
                cap = max(.16*gross,gross-required_cost-confirm_cost)
                active, cost = [], 0.
                for config in ordered:
                    candidate_cost = sum(self.budget.estimate(j) for j in design.gen_jobs(
                        self.refinement,[config],"search_dev_b",self.dev_seeds,tier=0))
                    if len(active)<min(4,len(ordered)) or cost+candidate_cost <= cap:
                        active.append(config)
                        cost += candidate_cost
                lock = self.freeze("REFINEMENT_LOCK.json",{"active":active,"complete_development_configurations":len(ranked),
                    "ranked":ranked,"stage_2_items":stable_id(self.refinement),"candidate_pool_size":len(ordered),
                    "gpu_worker_seconds_allocation":cap,"estimated_selected_worker_seconds":cost})
            self.stage = "search_dev_b"
            self.refined = lock["active"]
            feed.add(design.gen_jobs(self.refinement,self.refined,self.stage,self.dev_seeds,tier=0))
            return True,True
        if self.stage == "search_dev_b" and self.done(feed,self.stage):
            cached = self.locks/"CONFIRMATION_LOCK.json"
            if cached.exists():
                self.selection = read_json(cached)
            else:
                ranked = summary.ranking(self.store,self.stage,self.refinement,self.dev_seeds,self.refined)
                candidates = [r["config"] for r in ranked if r["id"] != stable_id(design.BASELINE)][:4]
                self.selection = self.freeze("CONFIRMATION_LOCK.json",{
                    "candidate_settings":candidates,"baseline":design.BASELINE,
                    "item_ids":[r["id"] for r in self.held_out],"panel_id":stable_id(self.held_out),
                    "seeds":list(design.SEEDS),"rules":RULES,"ranked_development":ranked})
            self.stage = "search_confirmation"
            eligible = self.selection["candidate_settings"]
            if eligible:
                feed.add(design.gen_jobs(self.held_out,[design.BASELINE,*eligible],self.stage,design.SEEDS,tier=0))
            else:
                self.store.events("adaptation_unavailable",phase=self.stage,reason="no complete nonbaseline development candidate")
                self.stage = "complete"
            return True,self.stage != "complete"
        if self.stage == "search_confirmation" and self.done(feed,self.stage):
            self.stage = "complete"
        if self.stage != "complete":
            return False,True
        if required or len(feed.todo) > 24:
            return False,False
        if self.waves is None:
            ranks = self.selection["ranked_development"] if self.selection else []
            candidates = list({stable_id(c):c for c in [design.BASELINE,*[r["config"] for r in ranks]]}.values())
            self.waves = design.optional_tiles(self.models,self.banks,self.old,candidates)
        tile = next(self.waves,None)
        if tile is None:
            return False,False
        wave,jobs = tile
        feed.wave = wave
        feed.add(jobs)
        add_reuse(self.reuse,self.old,self.banks,wave,wave+1)
        self.store.events("optional_expansion",wave=wave,jobs=len(jobs),basis="new prompt and benchmark item partitions")
        return True,False


def add_reuse(target, old, banks, start, end):
    for (name,key),observations in old.items():
        cap = design.BENCH_LIMITS[name]
        for item in banks[name][start*cap:end*cap]:
            if item["id"] in observations:
                target[(name,key)][item["id"]] = observations[item["id"]]


def pilots(configs, devices, attempt):
    sections = [
        ("perturb",{"items":design.language_cases("pilot-perturb",4),"specs":design.head_specs()[:4]},32),
        ("context",{"items":design.context_cases(1)[1:6]},50),
        ("generation",{"items":design.generation_cases("pilot",12),"settings":configs[0],"batch":6,"seed":701},1152),
        ("representation",{"items":design.language_cases("pilot-lens",6)},96),
        ("efficiency",{"items":design.language_cases("pilot-speed",4)},192),
        ("patch",{"items":design.language_cases("pilot-patch",4),"layers":[0,8,15]},60),
        ("tools",{"items":list(islice(design.assisted_items(600),520,524)),"seed":2081},512),
    ]
    gates = [design.make("gate","pilot",device=d,attempt=attempt,timeout=180) for d in devices]
    jobs = [design.make(k,"pilot",attempt=attempt,cost=cost,timeout=160,**payload) for k,payload,cost in sections]
    return gates,jobs


def restore_results(archive, output):
    """A fresh-directory restore for generated results only, with a manifest check."""
    from .evidence import digest
    if any(output.iterdir()):
        raise ValueError("Archive recovery requires a fresh output directory")
    with ZipFile(archive) as z:
        manifest = json.loads(z.read("RESULTS_MANIFEST.json"))
        members = {str(safe(row["path"])):row for row in manifest["files"]}
        if len(members) != len(manifest["files"]) or set(z.namelist()) != members.keys() | {"RESULTS_MANIFEST.json","CHECKSUMS.sha256"}:
            raise ValueError("Supplementary recovery archive members differ")
        for name,row in members.items():
            if not (name.startswith("shards/") or name in {"RUN_IDENTITY.json","job_ledger.jsonl","telemetry/samples.jsonl"}
                    or (name.startswith("manifests/") and name.endswith("_LOCK.json"))):
                continue
            info = z.getinfo(name)
            if info.file_size != row["bytes"]:
                raise ValueError(f"Recovery byte count differs: {name}")
            raw = z.read(info)
            if digest(raw) != row["sha256"]:
                raise ValueError(f"Recovery checksum differs: {name}")
            atomic(output/name,raw)


def reproduce(out):
    root = Path(__file__).resolve().parents[1]
    for directory in ("supplementary","campaign","lifelm_v02_week_3"):
        for file in sorted((root/directory).rglob("*")):
            if file.is_file() and file.suffix in {".py",".json"} and "__pycache__" not in file.parts:
                atomic(out/"reproduction"/file.relative_to(root),file.read_bytes())
    for name in ("golden_cpu.json","frozen_panels.json","EVALUATION_DATA_MANIFEST.json"):
        path = root/name
        if path.exists():
            atomic(out/"reproduction"/name,path.read_bytes())


def package(out, archive, check):
    """Publish only after CRC, membership and streaming SHA-256 verification."""
    records = []
    for path in sorted(p for p in out.rglob("*") if p.is_file() and p.name != ".campaign.lock"):
        check()
        relative = path.relative_to(out).as_posix()
        safe(relative)
        records.append({"path":relative,"bytes":path.stat().st_size,"sha256":sha_file(path)})
    manifest_bytes = (json.dumps({"version":1,"files":records},sort_keys=True)+"\n").encode()
    check_bytes = "".join(f"{r['sha256']}  {r['path']}\n" for r in records).encode()
    pending = archive.with_suffix(".zip.partial")
    if pending.exists():
        pending = archive.with_suffix(f".{time.time_ns()}.zip.partial")
    with ZipFile(pending,"x",allowZip64=True) as z:
        for row in records:
            check()
            name = row["path"]
            z.write(out/name,name,compress_type=ZIP_STORED if name.endswith(".gz") else ZIP_DEFLATED,
                    compresslevel=1)
        z.writestr("RESULTS_MANIFEST.json",manifest_bytes)
        z.writestr("CHECKSUMS.sha256",check_bytes)
    with ZipFile(pending) as z:
        expected = {r["path"]:r["sha256"] for r in records} | {
            "RESULTS_MANIFEST.json":hashlib.sha256(manifest_bytes).hexdigest(),
            "CHECKSUMS.sha256":hashlib.sha256(check_bytes).hexdigest()}
        if len(z.namelist()) != len(expected) or set(z.namelist()) != set(expected):
            raise RuntimeError("Supplementary archive membership differs")
        for name,want in expected.items():
            check()
            with z.open(name) as stream:
                actual = hashlib.file_digest(stream,"sha256").hexdigest()
            if actual != want:
                raise RuntimeError(f"Supplementary archive SHA-256 differs: {name}")
    check()
    checksum = sha_file(pending)
    pending.replace(archive)
    atomic(archive.with_suffix(".zip.sha256"),f"{checksum}  {archive.name}\n".encode())
    return checksum


def write_report(out, reason, coverage, receipts, seconds):
    lines = ["# LifeLM supplementary evaluation","","## Stop and coverage","",
             f"Run stopped after {seconds/3600:.2f} hours. Stop reason — {reason}.","",
             "| Category | Completed | Admitted plan | Incomplete |","| --- | --- | --- | --- |"]
    for name,row in sorted(coverage.items()):
        lines.append(f"| {name} | {row.get('completed',0)} | {row['planned']} | {row['planned']-row.get('completed',0)} |")
    lines += ["","Any optional wave beyond the last admitted wave remains unrun.",
              "Failed, skipped and censored shards remain in the coverage receipt and ledger.",
              "", "## Benchmarks and review",""]
    for name,row in sorted(receipts.items()):
        lines.append(f"- {name} — {row['status']}. {row.get('reason','See provenance and matched item counts.')}")
    lines += ["","Board-power integration excludes missing sample intervals. See resource accounting for coverage.",
              "Human ratings and external harness parity require separate evidence. The blinded review queue contains no ratings.",
              "Configuration results do not change the deployed preset.",""]
    atomic(out/"SUPPLEMENTARY_REPORT.md","\n".join(lines).encode())


def run(args):
    import torch
    started = args.started if args.started is not None else time.monotonic()
    hard = started + args.hours*3600
    budget = Budget(hard,args.reserve_minutes*60)
    def check():
        if time.monotonic() >= hard-10:
            raise TimeoutError("Supplementary consolidation reached the absolute deadline")
    if args.hours <= 0 or args.reserve_minutes < 5 or args.reserve_minutes*60 >= args.hours*3600:
        raise ValueError("Leave at least five minutes for consolidation within a positive wall budget")
    args.output.mkdir(parents=True,exist_ok=True)
    if args.resume_zip:
        restore_results(args.resume_zip,args.output)
    with exclusive(args.output):
        models = Models(args.assets)
        prior = Prior(args.prior)
        print("Authenticating 17 mounted checkpoints and tokenizer",flush=True)
        authenticated = models.check()
        if prior.json("manifests/historical_evaluation_plan.json") != list(models.models.values()):
            raise ValueError("Historical inventory differs between authenticated assets and prior production results")
        check()
        banks, receipts = benchmarks.panels(models,args.internet)
        old = benchmarks.previous_benchmarks(prior,banks)
        write_json(args.output/"PRODUCTION_AUDIT.json",audit(prior))
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())][:2]
        if len(devices) != 2:
            raise RuntimeError("Select GPU T4 x2. The supplementary production plan requires two CUDA devices.")
        inv = inventory(args.output)
        if any("T4" not in p["name"] for p in inv["devices"][:2]):
            raise RuntimeError("Expected two Tesla T4 GPUs")
        identity = {"software":design.VERSION,"assets":authenticated,"production_manifest":prior.receipt()["manifest_sha256"],
                    "benchmarks":{k:{f:r.get(f) for f in ("status","sha256","revision","split")} for k,r in receipts.items()}}
        path = args.output/"RUN_IDENTITY.json"
        if path.exists() and read_json(path) != identity:
            raise ValueError("Resume inputs or protocol differ")
        write_json(path,identity)
        write_json(args.output/"BENCHMARK_PROVENANCE.json",receipts)
        write_json(args.output/"ENVIRONMENT.json",inv)
        store = Store(args.output,reserve=1_200_000_000,max_shard_bytes=1_250_000_000)
        reused = defaultdict(dict)
        configs = design.initial_configs(prior)
        adaptive = Adaptive(store,configs,list(models.models),banks,old,reused,budget)
        feed = Feed(store)
        ready = design.required(models.models,banks,old,configs)
        feed.add(ready)
        write_json(args.output/"manifests"/"REQUIRED_JOB_PLAN.json",
                   [{"id":j["id"],"category":j["category"],"cost":j["cost"],"model":j["model"]} for j in ready])
        write_json(args.output/"manifests"/"MATCHED_PRIMARY_ITEMS.json",
                   {n:[r["id"] for r in v[:design.BENCH_LIMITS[n]]] for n,v in banks.items()})
        check()
        attempt = time.time_ns()
        cache_dir = Path(tempfile.mkdtemp(prefix="lifelm-supp-inputs-"))
        cache = cache_dir / "bank.json"
        write_json(cache,{name:{row["id"]:row for row in rows} for name,rows in banks.items()})
        worker_input = {"assets":args.assets,"bank":cache}
        with Monitor(args.output/"telemetry"/"samples.jsonl",started) as monitor:
            with RollingScheduler(store,worker_input,[(d,"model",2) for d in devices],worker_target=process_main,
                                  monitor=monitor,budget=budget,started=started) as scheduler:
                monitor.phase="pilot"
                gates,jobs=pilots(configs,devices,attempt)
                scheduler.run(gates,min(budget.work_deadline,time.monotonic()+240))
                for slot, gate in zip(scheduler.slots, gates):
                    if store.index.get(gate["id"],{}).get("status") != "completed":
                        slot.gate_status = "disabled"
                        slot.disabled = True
                        store.events("gate_unavailable",device=slot.device,
                                     reason="Reference gate did not commit successfully")
                scheduler.run(jobs,min(budget.work_deadline,time.monotonic()+360))
                write_json(args.output/"PILOT_PROJECTION.json",{"rates":budget.rates(),
                           "remaining_required_ideal_seconds":sum(budget.estimate(j) for j in ready if j["id"] not in store.index)/2,
                           "work_deadline_seconds_from_start":budget.work_deadline-started,
                           "maximum_session_hours":args.hours})
                monitor.phase="supplementary"
                reason = scheduler.run_rolling(feed,adaptive.advance)
                resource = {"worker_recoveries":scheduler.recovery_count,"worker_active_seconds":scheduler.active_seconds}
        coverage = feed.coverage()
        receipts_path = args.output/"SESSION_COVERAGE.json"
        seconds = time.monotonic()-started
        write_json(receipts_path,{"stop_reason":reason,"coverage":coverage,"elapsed_work_seconds":seconds,
                                 "optional_wave_admitted":feed.wave,"maximum_optional_waves":design.OPTIONAL_WAVES,
                                 "adaptive_search_stage":adaptive.stage,"asset_authentication":"SHA-256 and checkpoint identity",
                                 "budget_hours":args.hours,"finalization_reserve_seconds":hard-budget.work_deadline,
                                 "per_worker_cost":budget.rates(),**resource})
        write_report(args.output,reason,coverage,receipts,seconds)
        # Preserve an index of reused rows, rather than republishing source data or results ZIPs.
        write_json(args.output/"PRODUCTION_REUSE_INDEX.json",
                   [{"benchmark":n,"model":m,"item_id":i,"job_id":r["production_job_id"]}
                    for (n,m),rows in reused.items() for i,r in rows.items()])
        reproduce(args.output)
        try:
            def check_summary():
                if time.monotonic() >= hard - max(140,60 + 2*store.bytes/10_000_000):
                    raise TimeoutError("Time reserved for verified result packaging")
            summary.scientific_summary(store,reused,adaptive.selection,check_summary)
        except Exception as exc:
            write_json(args.output/"SUMMARY_STATUS.json",{"status":"partial","reason":f"{type(exc).__name__}: {exc}"})
            print(f"Summary incomplete. Packaging available committed evidence: {exc}",flush=True)
        else:
            write_json(args.output/"SUMMARY_STATUS.json",{"status":"written","see":"OUTCOMES.json"})
        checksum=package(args.output,args.archive,check)
        print(f"Verified {args.archive} SHA-256 {checksum}. {reason}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--hours",type=float,default=7.5)
    p.add_argument("--reserve-minutes",type=float,default=18)
    p.add_argument("--started",type=float)
    p.add_argument("--internet",action="store_true")
    p.add_argument("--resume-zip",type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
