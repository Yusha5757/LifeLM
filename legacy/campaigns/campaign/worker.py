"""Persistent process per GPU. Worker-local models, caches and random generators."""
from collections import Counter
import gc
import os
import resource
import re
import threading
import time
import traceback

import torch

from lifelm_v02_week_3.inference.candidates import assess_candidate, rank_candidates
from lifelm_v02_week_3.inference.prompting import format_prompt
from lifelm_v02_week_3.inference.stopping import detect_generation_stop

from .assets import APPROVED, MODEL_CONFIG, load, stable_id
from .benchmarks import evaluate
from .data import COMMON_TEXT, FEW_SHOT, context_ids
from .gate import verify
from .historical import load_additional
from .generation import Row, generate_batch, native_reference, sync
from .metrics import objective, prefix_tokens, score
from .research import investigate, representation
from .scoring import ItemUnavailable, likelihood, text_score
from .search import BASELINE


def formatted(tokenizer, item, settings):
    if "input_ids" in item:
        ids = item["input_ids"]
        return tokenizer.decode(ids), ids
    mode = settings.get("prompt_mode", "chat")
    text = item["prompt"]
    if mode == "training":
        # FCL-03 training rendered these same delimiters in its conversational arms.
        prompt = f"User: {text.strip()}\nAssistant:"
    else:
        prompt = format_prompt(text, mode, examples=FEW_SHOT, evidence=item.get("evidence", ()))
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    context = settings.get("effective_context", 2048)
    reserve = min(settings.get("output_reservation", 96), settings.get("max_new_tokens", 96), context - 1)
    ceiling = min(settings.get("context_budget", 384), context - reserve)
    if len(ids) > ceiling:
        policy = settings.get("input_truncation", "error")
        if policy == "error":
            # Research context/budget sweeps use an explicitly recorded tail truncation.
            if context >= 2048 and settings.get("context_budget", 384) >= 384:
                raise ItemUnavailable("Formatted prompt exceeds the frozen application input budget")
            policy = "left"
        ids = ids[-ceiling:] if policy == "left" else ids[:ceiling]
    return prompt, ids


def generated(model, tokenizer, job, gate_mode, deadline):
    settings = job["settings"]
    items = job["items"]
    seed = job.get("seed", 42)
    per_batch = job.get("batch", 4)
    mode = job.get("execution", gate_mode)
    if mode in {"disabled", "forward_only"}:
        raise ItemUnavailable(f"Generation gate selected {mode}")
    candidates = settings.get("candidate_count", 1)
    # Reserve a deterministic second candidate for a bounded quality retry.
    rounds = max(candidates, 2 if settings.get("quality_retry") else 1)
    extracted = []
    invalid = []
    for item in items:
        try:
            prompt, ids = formatted(tokenizer, item, settings)
            extracted.append((item, prompt, ids))
        except (ItemUnavailable, ValueError) as error:
            invalid.append({"item_id": item["id"], "status": "unavailable", "reason": str(error)})
    extracted.sort(key=lambda p: len(p[2]))
    records = list(invalid)
    workload = Counter()
    stats = []
    if mode != "batched":
        per_batch = 1
    for start in range(0, len(extracted), per_batch):
        if time.monotonic() >= deadline:
            raise TimeoutError("Generation reached the scheduler deadline")
        group = extracted[start:start + per_batch]
        prompts = [data[2] for data in group]
        # Within a job, the same seed is a common random number across prompts.
        all_rows = [[] for _ in group]
        consumed_times = [0.] * len(group)
        for attempt in range(rounds):
            active = [i for i in range(len(group))
                      if attempt < candidates or all_rows[i][0]["score"]["degenerate"]
                      or not all_rows[i][0]["text"].strip()]
            if not active:
                continue
            use = [prompts[i] for i in active]
            attempt_seed = seed + attempt * 100_003
            if mode == "batched":
                rows, evidence = generate_batch(model, tokenizer, use, settings, [attempt_seed] * len(use),
                                                deadline=deadline)
            else:
                stamp = time.monotonic()
                ids, reason = native_reference(model, tokenizer, use[0], settings, seed=attempt_seed)
                tf = {"nll": [], "entropy": []}
                if ids:
                    tf = likelihood(model, use[0], ids)
                rows = [Row(use[0], settings["max_new_tokens"], attempt_seed, generated=ids, reason=reason,
                            logps=[-n for n in tf["nll"]], entropies=tf["entropy"],
                            eos_event=("forced" if len(ids) < len(settings.get("forced_token_ids", ())) else "natural")
                            if reason == "eos" else None)]
                evidence = {"batch": 1, "seconds": time.monotonic() - stamp, "cache": settings.get("kv_cache_enabled", True),
                            "physical_tokens": None, "teacher_forced_tokens": tf.get("teacher_forced_tokens", 0)}
            candidates_tokens = sum(len(row.generated) for row in rows)
            workload["generated_tokens_all_candidates"] += candidates_tokens
            workload["retry_tokens"] += candidates_tokens if attempt >= candidates else 0
            workload["logical_prompt_tokens"] += sum(len(ids) for ids in use)
            for k in ("physical_tokens", "logical_tokens", "padding_or_inactive_tokens", "forward_batches",
                      "analytic_forward_flops", "teacher_forced_tokens"):
                if evidence.get(k) is not None:
                    workload[k] += evidence[k]
            stats.append(evidence)
            for i, row in zip(active, rows):
                item, prompt, ids = group[i]
                text = tokenizer.decode(row.generated)
                if row.reason == "stop_sequence":
                    text, _ = detect_generation_stop(text, tuple(settings.get("custom_stop_strings", ())),
                                                     role_stopping=settings.get("role_delimiter_stopping", False))
                utilities = score(text, item, row.reason, row.generated, row.eos_event)
                if item.get("gsm8k"):
                    marked = re.search(r"####\s*([+-]?[0-9][0-9,]*(?:\.[0-9]+)?)\s*\.?\s*$", text)
                    extracted_answer = marked.group(1).replace(",", "") if marked else text.strip()
                    utilities["objective_correct"] = objective(extracted_answer, item["answer"], "numeric")
                    utilities["utility"] = int(utilities["objective_correct"] and utilities["valid"])
                    utilities["answer_extractor"] = "terminal #### marker or entire numeric-only answer"
                assessment = assess_candidate(text, row.generated, row.reason, question=item.get("prompt", ""))
                consumed_times[i] += evidence["seconds"]
                all_rows[i].append({"text": text, "token_ids": row.generated, "stop": row.reason,
                                    "score": utilities, "assessment": assessment,
                                    "token_logp": row.logps, "token_entropy": row.entropies,
                                    "eos_event": row.eos_event, "seed": row.seed, "batch": evidence["batch"],
                                    "ttft": row.times[0] if row.times else None,
                                    "inter_token_seconds": [b-a for a, b in zip(row.times, row.times[1:])]})
        for i, ((item, prompt, ids), options) in enumerate(zip(group, all_rows)):
            kind = settings.get("candidate_ranking", "backend")
            if len(options) == 1:
                best = 0
            elif kind == "backend":
                best = rank_candidates([{"quality": r["assessment"]} for r in options])
            else:
                power = {"sum": 0, "mean": 1, "length": settings.get("length_exponent", .5)}[kind]
                best = max(range(len(options)), key=lambda j: sum(options[j]["token_logp"]) /
                           len(options[j]["token_logp"]) ** power if options[j]["token_logp"] else float("-inf"))
            chosen = options[best]
            records.append(chosen | {
                "item_id": item["id"], "prompt": item.get("prompt"), "formatted_prompt": prompt, "input_ids": ids,
                "target": item.get("answer"), "kind": item.get("kind"), "task": item.get("task"),
                "template": item.get("template"), "difficulty": item.get("difficulty"), "pair_id": item.get("pair_id"),
                "perturbation": item.get("perturbation"), "context_position": item.get("context_position"),
                "requested_config": settings, "effective_config": settings | {"execution": mode, "input_tokens": len(ids)},
                "seed": seed, "config_id": job.get("config_id", stable_id(settings)), "experiment_id": job["id"],
                "model": job.get("model", "final"), "checkpoint_hash": APPROVED[job.get("model", "final")][1],
                "tokenizer_hash": APPROVED["tokenizer"][1], "precision": job.get("precision", "fp32"),
                "device": str(model.token_embedding.weight.device), "generation_seconds": consumed_times[i],
                "candidate_count_executed": len(options), "selected_candidate": best,
                "oracle_candidate_correct": any(option["score"]["objective_correct"] for option in options),
                "candidates": options if len(options) > 1 else [],
            })
    return records, {"workload": dict(workload), "batches": stats, "executed_mode": mode}


def performance(model, tokenizer, job, gate_mode, deadline):
    if gate_mode in {"forward_only", "disabled"}:
        raise ItemUnavailable("Performance generation unavailable after gate")
    device = model.token_embedding.weight.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    prompt_len = job["prompt_length"]
    out_len = job["output_length"]
    settings = BASELINE | {"max_new_tokens": out_len, "repetition_penalty": 1.0, "repetition_guard": False,
                          "eos_stopping": False, "kv_cache_enabled": job["cache"]}
    ids = context_ids(tokenizer, prompt_len, .5) if prompt_len >= 40 else [301, 44, 102] * prompt_len
    ids = ids[:prompt_len]
    batch = job.get("batch", 1)
    if gate_mode != "batched" and batch > 1:
        raise ItemUnavailable("Requested batch size requires passing the batch gate")
    samples = []
    for _ in range(job.get("repeats", 3) + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError("Performance cell reached deadline")
        sync(device)
        if gate_mode == "batched":
            generations, stats = generate_batch(model, tokenizer, [ids] * batch, settings, [42] * batch, deadline=deadline)
            counts = [len(row.generated) for row in generations]
            ttft = [row.times[0] for row in generations if row.times]
        else:
            start = time.monotonic()
            response, reason = native_reference(model, tokenizer, ids, settings)
            sync(device)
            stats = {"seconds": time.monotonic() - start, "batch": batch, "cache": job["cache"], "stop": reason}
            counts, ttft = [len(response)], []
        sync(device)
        stats.update({"generated_tokens": sum(counts), "ttft_seconds": ttft, "raw_prompt_tokens": batch * prompt_len,
                      "tokens_per_second": sum(counts) / max(stats["seconds"], 1e-9)})
        samples.append(stats)
    return [{"samples": samples[1:], "warmup": samples[0], "batch": batch, "prompt_length": prompt_len,
             "output_length": out_len, "precision": job.get("precision", "fp32"), "device": str(device),
             "cache": job["cache"], "rss_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             "peak_gpu_allocated": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
             "peak_gpu_reserved": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None}], {}


class Engine:
    def __init__(self, root, device):
        self.device = device
        self.root = root
        self.active = None
        self.model = self.tokenizer = None
        self.reference_modes = {}

    def model_for(self, key, precision):
        stamp = time.monotonic()
        changed = self.active != (key, precision)
        if changed:
            self.model = self.tokenizer = None
            self.active = None
            gc.collect()
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
            if key in APPROVED:
                self.model, self.tokenizer = load(self.root, key, self.device, precision)
            elif precision == "fp32":
                self.model, self.tokenizer = load_additional(self.root, key, self.device)
            else:
                raise ItemUnavailable("Historical extensions use the FP32 reference engine")
            self.active = (key, precision)
        return self.model, self.tokenizer, time.monotonic() - stamp if changed else 0.

    def execute(self, job, deadline):
        kind = job["kind"]
        if kind == "probe_raise":
            raise RuntimeError("intentional worker exception")
        if kind == "probe_crash":
            os._exit(90)
        if kind == "probe_timeout":
            time.sleep(90)
        if kind == "probe_ok":
            return [{"value": 42}], {}
        if kind == "contextual_tools":
            from .assisted import contextual
            return contextual(), {}
        if kind == "tools":
            from .tool_tests import calculator, math_and_router, retrieval
            funcs = {"calculator": lambda: calculator(job["count"]), "math": math_and_router,
                     "retrieval": lambda: retrieval(job["count"], job["lookup_config"])}
            return list(funcs[job["suite"]]()), {}
        key = job.get("model", "final")
        precision = job.get("precision", "fp32")
        model, tokenizer, load_seconds = self.model_for(key, precision)
        if kind == "gate":
            evidence = verify(model, tokenizer, precision)
            self.reference_modes[precision] = evidence["mode"]
            return [evidence], {"model_load_seconds": load_seconds}
        gate_mode = self.reference_modes.get(precision)
        if precision == "int8":
            gate_mode = "sequential"
        if gate_mode is None:
            if key != "final":
                reference, ref_tokenizer, reference_load = self.model_for("final", precision)
                evidence = verify(reference, ref_tokenizer, precision)
                del reference, ref_tokenizer
                model, tokenizer, reload_time = self.model_for(key, precision)
                load_seconds += reference_load + reload_time
            else:
                evidence = verify(model, tokenizer, precision)
            gate_mode = evidence["mode"]
            self.reference_modes[precision] = gate_mode
        else:
            evidence = None
        if gate_mode == "disabled":
            raise ItemUnavailable("Worker precision did not pass the forward gate")
        records = []
        meta = {}
        if kind == "historical_ladder":
            from .legacy import transformer_probe
            records = transformer_probe(model, tokenizer, short=job["short"], generation_enabled=gate_mode != "forward_only")
            meta = {"parameters":sum(p.numel() for p in model.parameters()),
                    "context_capacity":model.config["context_length"],
                    "process_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "peak_gpu_allocated_bytes":torch.cuda.max_memory_allocated(self.device) if self.device.startswith("cuda") else None}
        elif kind == "head_pairs":
            from .causal import pairs
            records = pairs(model, tokenizer, job["cases"])
        elif kind == "induction":
            from .causal import induction
            records = induction(model, tokenizer, job["induction_seeds"], discovery=job["induction_discovery"])
        elif kind == "weight_drift":
            from .causal import drift
            if job["other"] in APPROVED:
                other, _ = load(self.root, job["other"], self.device)
            else:
                other, _ = load_additional(self.root, job["other"], self.device)
            records = drift(model, other, rank=6 if job["short"] else 16, short=job["short"])
        elif kind == "assisted":
            from .assisted import four_arms
            records, meta = four_arms(model, tokenizer, job, gate_mode, deadline)
        elif kind == "generation":
            records, meta = generated(model, tokenizer, job, gate_mode, deadline)
        elif kind == "performance":
            records, meta = performance(model, tokenizer, job, gate_mode, deadline)
        elif kind == "research":
            records = [investigate(model, tokenizer, case) | case for case in job["cases"]]
        elif kind == "representation":
            if job["other"] == "random_control":
                from lifelm_v02_week_3.transformer import LifeLMGPT
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(13142)
                    other = LifeLMGPT(MODEL_CONFIG).requires_grad_(False).eval().to(self.device)
            elif job["other"] in APPROVED:
                other, _ = load(self.root, job["other"], self.device)
            else:
                other, _ = load_additional(self.root, job["other"], self.device)
            records = [representation(model, other, tokenizer, COMMON_TEXT[:3]) | {"other": job["other"]}]
        elif kind == "context":
            item = job["item"].copy()
            item["input_ids"] = context_ids(tokenizer, job["context_length"], job["placement"], item["answer"])
            item["context_position"] = job["placement"]
            item["prompt"] = tokenizer.decode(item["input_ids"])
            try:
                records, meta = generated(model, tokenizer, job | {"items": [item]}, gate_mode, deadline)
            except ItemUnavailable:
                records = [{"item_id": item["id"], "status": "generation_unavailable"}]
            target = tokenizer.encode(" " + item["answer"]).ids
            records[0]["conditional_likelihood"] = likelihood(model, item["input_ids"], target)
            records[0]["context_length"] = job["context_length"]
            records[0]["context_position"] = job["placement"]
        elif kind in {"teacher", "benchmark", "conditional"}:
            for item in job["items"]:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Scoring reached deadline")
                try:
                    if kind == "teacher":
                        evaluation = text_score(model, tokenizer, item["text"])
                    elif kind == "benchmark":
                        evaluation = evaluate(model, tokenizer, item, job["benchmark"])
                    else:
                        prompt, _ = formatted(tokenizer, item, BASELINE)
                        prefix, target = prefix_tokens(tokenizer, prompt, " " + item["answer"])
                        evaluation = likelihood(model, prefix, target)
                    records.append({"item_id": item["id"], "item": item, "model": key, "status": "scored", **evaluation})
                except (ItemUnavailable, ValueError) as error:
                    records.append({"item_id": item["id"], "item": item, "model": key,
                                    "status": "unscored", "reason": str(error)})
        else:
            raise ValueError(f"Unknown unit of work: {kind}")
        return records, meta | {"model_load_seconds": load_seconds, "model": key, "precision": precision,
                                "worker_gate": evidence, "gate_mode": gate_mode}


def process_main(conn, root, device, threads):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    engine = Engine(root, device)
    send_lock = threading.Lock()
    stopped = threading.Event()

    def send(message):
        with send_lock:
            conn.send(message)

    def pulse():
        while not stopped.wait(5):
            try:
                send({"event": "heartbeat"})
            except (OSError, EOFError):
                return

    send({"event": "ready", "device": device, "pid": os.getpid()})
    heartbeat = threading.Thread(target=pulse, daemon=True)
    heartbeat.start()
    while True:
        message = conn.recv()
        if message is None:
            break
        job, deadline = message
        wall, cpu = time.monotonic(), time.process_time()
        send({"event": "began", "job_id": job["id"]})
        try:
            records, meta = engine.execute(job, deadline)
            send({"event": "result", "job_id": job["id"], "records": records, "meta":
                       meta | {"device": device, "wall_seconds": time.monotonic() - wall,
                               "process_cpu_seconds": time.process_time() - cpu}})
        except Exception as error:
            oom = isinstance(error, torch.cuda.OutOfMemoryError)
            send({"event": "error", "job_id": job["id"], "reason": str(error), "oom": oom,
                       "unsupported": isinstance(error, ItemUnavailable), "timeout": isinstance(error, TimeoutError),
                       "traceback": traceback.format_exc(limit=8)})
            if oom and device.startswith("cuda"):
                gc.collect()
                torch.cuda.empty_cache()
    stopped.set()
    heartbeat.join(timeout=.2)
    conn.close()
