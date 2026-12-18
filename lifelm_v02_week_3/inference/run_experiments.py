
from pathlib import Path
from time import perf_counter, process_time
from datetime import datetime
from collections import Counter

import csv
import hashlib
import json
import os
import platform
import resource

import torch
import tokenizers

from lifelm_v02_week_3.inference.load_model import load_assets
from lifelm_v02_week_3.inference.context import encode_prompt
from lifelm_v02_week_3.inference.engine import generate_text


# ============================================================
# 1. BASE GENERATION SETTINGS
# ============================================================

BASE = {
    "temperature": 0.85,
    "top_k": None,
    "top_p": 0.92,
    "repetition_penalty": 1.0,
    "repetition_window": 64,
    "max_new_tokens": 96,
    "seed": 42
}


# ============================================================
# 2. EXPERIMENT CONFIGURATIONS
# ============================================================

CONFIGS = {
    "baseline": {},

    "greedy": {"temperature": 0},

    "temp_070": {"temperature": 0.7},
    "temp_100": {"temperature": 1.0},

    "top_p_088": {"top_p": 0.88},
    "top_p_096": {"top_p": 0.96},
    "temperature_only": {"top_p": 1.0},

    "top_k_20": {"top_k": 20},
    "top_k_50": {"top_k": 50},

    "top_k_only": {
        "top_k": 50,
        "top_p": 1.0
    },

    "penalty_105": {
        "repetition_penalty": 1.05
    },

    "penalty_110": {
        "repetition_penalty": 1.1
    },

    "short": {
        "max_new_tokens": 48
    },

    "extended": {
        "max_new_tokens": 160
    },

    "combo_1": {
        "temperature": 0.7,
        "top_p": 0.88,
        "repetition_penalty": 1.1
    },

    "combo_2": {
        "top_k": 50,
        "repetition_penalty": 1.1
    },

    "explicit_stops": {}
}


# ============================================================
# 3. DEVELOPMENT QUESTIONS
# ============================================================

TASKS = [
    (
        "ML",
        "What is gradient descent?",
        "Gradient descent is",
        "An optimization method that updates parameters "
        "in the direction of the negative gradient "
        "to minimize an objective function."
    ),

    (
        "Math",
        "What is the derivative of x^2?",
        "The derivative of x^2 is",
        "2x, using the power rule."
    ),

    (
        "English",
        "What is the difference between affect and effect?",
        "The difference between affect and effect is",
        "Affect is usually a verb meaning to influence. "
        "Effect is usually a noun meaning a result."
    )
]

FORMATS = ["raw", "continuation", "qa", "chat"]

SEEDS = [42]


# ============================================================
# 4. OPTIONAL ENERGY AND COST SETTINGS
# ============================================================

# Leave these as None unless reliable values are available.

ASSUMED_SYSTEM_WATTS = None
ELECTRICITY_RATE_PER_KWH = None
CURRENCY = "PKR"


# ============================================================
# 5. EXPECTED ARTIFACT IDENTITIES
# ============================================================

EXPECTED_CHECKPOINT_SHA256 = (
    "8e8f1ae077abeb1a9604f8bfe16239a4ffec9551844b72fd7cd6de4f0cb44de0"
)

EXPECTED_TOKENIZER_SHA256 = (
    "157139295bf7fc4c8e6251bc1517e1ca90ea1fe869956d67f3bf72bc429891ec"
)


# ============================================================
# 6. REPRODUCIBILITY UTILITIES
# ============================================================

def file_hash(path):

    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def get_source_hashes():

    inference_dir = Path(__file__).resolve().parent
    project_dir = inference_dir.parent

    paths = [
        inference_dir / "load_model.py",
        inference_dir / "sampling.py",
        inference_dir / "engine.py",
        inference_dir / "stopping.py",
        inference_dir / "prompting.py",
        inference_dir / "context.py",
        project_dir / "transformer.py",
        Path(__file__).resolve()
    ]

    return {
        str(path.relative_to(project_dir)): file_hash(path)
        for path in paths
    }


# ============================================================
# 7. HARDWARE AND MEMORY MEASUREMENTS
# ============================================================

def read_proc_kib(path, field):

    try:
        with open(path, encoding="utf-8") as file:

            for line in file:
                if line.startswith(field + ":"):
                    return int(line.split()[1])

    except (OSError, ValueError):
        return None

    return None


def get_cpu_name():

    try:
        with open("/proc/cpuinfo", encoding="utf-8") as file:

            for line in file:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()

    except OSError:
        pass

    return platform.processor() or "Unknown"


def get_memory():

    rss_kib = read_proc_kib(
        "/proc/self/status",
        "VmRSS"
    )

    return {
        "rss_mib": (
            rss_kib / 1024
            if rss_kib is not None
            else None
        ),

        "process_peak_rss_mib": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1024
        )
    }


def get_system_info():

    ram_kib = read_proc_kib(
        "/proc/meminfo",
        "MemTotal"
    )

    return {
        "operating_system": platform.platform(),
        "architecture": platform.machine(),
        "cpu": get_cpu_name(),
        "logical_cpu_count": os.cpu_count(),

        "total_ram_gib": (
            ram_kib / (1024 ** 2)
            if ram_kib is not None
            else None
        ),

        "python_version": platform.python_version(),
        "pytorch_version": str(torch.__version__),
        "tokenizers_version": tokenizers.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "device": "cpu"
    }


# ============================================================
# 8. OUTPUT QUALITY INDICATORS
# ============================================================

def calculate_quality_metrics(text, generated_ids):

    token_count = len(generated_ids)

    trigrams = [
        tuple(generated_ids[i:i + 3])
        for i in range(token_count - 2)
    ]

    return {
        "empty_response": not bool(text.strip()),

        "response_characters": len(text),

        "response_words": len(text.split()),

        "unique_token_ratio": (
            len(set(generated_ids)) / token_count
            if token_count > 0
            else None
        ),

        "repeated_trigram_ratio": (
            1 - len(set(trigrams)) / len(trigrams)
            if trigrams
            else None
        )
    }


# ============================================================
# 9. OPTIONAL ENERGY ESTIMATES
# ============================================================

def estimate_energy(seconds):

    if ASSUMED_SYSTEM_WATTS is None:

        return {
            "estimated_energy_kwh": None,
            "estimated_electricity_cost": None
        }

    energy_kwh = (
        ASSUMED_SYSTEM_WATTS * seconds
        / 3_600_000
    )

    cost = (
        energy_kwh * ELECTRICITY_RATE_PER_KWH
        if ELECTRICITY_RATE_PER_KWH is not None
        else None
    )

    return {
        "estimated_energy_kwh": energy_kwh,
        "estimated_electricity_cost": cost
    }


# ============================================================
# 10. BUILD THE EXPERIMENT PLAN
# ============================================================

def build_experiment_plan():

    plan = []

    for name, changes in CONFIGS.items():

        for domain, question, continuation, reference in TASKS:

            for mode in FORMATS:

                stop_sequences = ()

                if name == "explicit_stops":

                    if mode == "qa":
                        stop_sequences = ("\nQuestion:",)

                    elif mode == "chat":
                        stop_sequences = ("\nUser:",)

                    else:
                        continue

                for seed in SEEDS:

                    settings = {
                        **BASE,
                        **changes,
                        "seed": seed
                    }

                    plan.append({
                        "configuration": name,
                        "domain": domain,
                        "question": question,
                        "continuation": continuation,
                        "reference_answer": reference,
                        "mode": mode,
                        "settings": settings,
                        "stop_sequences": stop_sequences
                    })

    return plan


# ============================================================
# 11. EXECUTE ONE EXPERIMENT
# ============================================================

def run_one_experiment(
    experiment,
    model,
    tokenizer,
    config,
    eos_id
):

    settings = experiment["settings"]
    mode = experiment["mode"]

    request_start = perf_counter()
    request_cpu_start = process_time()

    memory_before = get_memory()

    if mode == "continuation":

        user_text = experiment["continuation"]
        prompt_mode = "raw"

    else:

        user_text = experiment["question"]
        prompt_mode = mode

    prompt, prompt_ids = encode_prompt(
        user_text,
        tokenizer,
        context_length=config["context_length"],
        max_new_tokens=settings["max_new_tokens"],
        mode=prompt_mode
    )

    generation_start = perf_counter()
    generation_cpu_start = process_time()

    text, generated_ids, reason = generate_text(
        model,
        prompt_ids,
        tokenizer,
        context_length=config["context_length"],
        eos_id=eos_id,
        stop_sequences=experiment["stop_sequences"],
        **settings
    )

    generation_seconds = (
        perf_counter() - generation_start
    )

    generation_cpu_seconds = (
        process_time() - generation_cpu_start
    )

    request_seconds = perf_counter() - request_start

    request_cpu_seconds = (
        process_time() - request_cpu_start
    )

    memory_after = get_memory()

    generated_count = len(generated_ids)

    # EOS requires a forward pass but is not appended
    # to the generated IDs.

    forward_passes = generated_count + int(reason == "eos")

    # Our uncached engine processes the entire growing
    # sequence during every forward pass.

    processed_positions = (
        forward_passes * len(prompt_ids)
        + forward_passes * (forward_passes - 1) // 2
    )

    return {
        "status": "success",

        "prompt": prompt,
        "prompt_ids": prompt_ids,
        "prompt_tokens": len(prompt_ids),

        "response": text,
        "generated_ids": generated_ids,
        "generated_tokens": generated_count,

        "clean_text_reencoded_tokens": (
            len(tokenizer.encode(text).ids)
        ),

        "stop_reason": reason,

        "truncated_by_limit": (
            reason in ("max_tokens", "context_limit")
        ),

        "generation_seconds": generation_seconds,
        "generation_cpu_seconds": generation_cpu_seconds,
        "request_seconds": request_seconds,
        "request_cpu_seconds": request_cpu_seconds,

        "tokens_per_second": (
            generated_count / generation_seconds
            if generation_seconds > 0
            else None
        ),

        "average_cpu_cores_used": (
            generation_cpu_seconds / generation_seconds
            if generation_seconds > 0
            else None
        ),

        "forward_passes_inferred": forward_passes,

        "processed_token_positions_inferred": (
            processed_positions
        ),

        "rss_before_mib": memory_before["rss_mib"],

        "rss_after_mib": memory_after["rss_mib"],

        "process_peak_rss_mib": (
            memory_after["process_peak_rss_mib"]
        ),

        **calculate_quality_metrics(text, generated_ids),

        **estimate_energy(generation_seconds)
    }


# ============================================================
# 12. MAIN EXPERIMENT RUNNER
# ============================================================

def main():

    total_start = perf_counter()
    total_cpu_start = process_time()

    checkpoint_path = (
        Path.home()
        / "Downloads/LIFE_LM TRAINING"
        / "KAGGLE_FINAL_Training_for_real_this_Time"
        / "FINAL_KAGGLE_TRAINING_11hr"
        / "best_model.pt"
    )

    tokenizer_path = (
        Path(__file__).resolve().parents[1]
        / "data/bpe_16k/tokenizer.json"
    )

    output_dir = (
        Path(__file__).resolve().parent
        / "experiments"
    )

    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S_%f"
    )

    jsonl_path = output_dir / f"sweep_{timestamp}.jsonl"
    csv_path = output_dir / f"sweep_{timestamp}.csv"
    summary_path = output_dir / f"summary_{timestamp}.json"

    plan = build_experiment_plan()

    print("Planned experiments:", len(plan))

    # --------------------------------------------------------
    # Verify the exact checkpoint and tokenizer
    # --------------------------------------------------------

    print("Verifying artifact hashes...", flush=True)

    checkpoint_hash = file_hash(checkpoint_path)
    tokenizer_hash = file_hash(tokenizer_path)

    if checkpoint_hash != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA-256 mismatch")

    if tokenizer_hash != EXPECTED_TOKENIZER_SHA256:
        raise ValueError("Tokenizer SHA-256 mismatch")

    print("Artifact identities verified")

    # --------------------------------------------------------
    # Load the actual model once
    # --------------------------------------------------------

    print("Loading model...", flush=True)

    load_start = perf_counter()
    load_cpu_start = process_time()

    model, tokenizer, config, eos_id = load_assets(
        checkpoint_path,
        tokenizer_path
    )

    model_load_seconds = perf_counter() - load_start

    model_load_cpu_seconds = (
        process_time() - load_cpu_start
    )

    metadata = {
        "type": "metadata",

        "timestamp": datetime.now().astimezone().isoformat(),

        "checkpoint_file": checkpoint_path.name,
        "checkpoint_step": 41851,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_bytes": checkpoint_path.stat().st_size,

        "tokenizer_file": tokenizer_path.name,
        "tokenizer_sha256": tokenizer_hash,

        "source_hashes": get_source_hashes(),
        "system": get_system_info(),

        "model_config": config,

        "model_parameters": sum(
            p.numel() for p in model.parameters()
        ),

        "model_training_mode": model.training,

        "vocabulary_size": tokenizer.get_vocab_size(),
        "context_length": config["context_length"],
        "eos_id": eos_id,

        "model_load_seconds": model_load_seconds,
        "model_load_cpu_seconds": model_load_cpu_seconds,
        "memory_after_loading": get_memory(),

        "base_settings": BASE,
        "configurations": CONFIGS,
        "tasks": TASKS,
        "formats": FORMATS,
        "seeds": SEEDS,
        "planned_runs": len(plan),

        "repetition_detection": True,
        "repetition_min_span": 8,
        "repetition_max_span": 32,
        "repetition_required_copies": 3,

        "assumed_system_watts": ASSUMED_SYSTEM_WATTS,
        "electricity_rate_per_kwh": ELECTRICITY_RATE_PER_KWH,
        "currency": CURRENCY,

        "evaluation_type": "development_screening",
        "final_test_used": False
    }

    csv_fields = [
        "run",
        "status",
        "configuration",
        "domain",
        "mode",
        "temperature",
        "top_k",
        "top_p",
        "repetition_penalty",
        "repetition_window",
        "max_new_tokens",
        "seed",
        "prompt_tokens",
        "generated_tokens",
        "stop_reason",
        "empty_response",
        "truncated_by_limit",
        "unique_token_ratio",
        "repeated_trigram_ratio",
        "generation_seconds",
        "generation_cpu_seconds",
        "request_seconds",
        "request_cpu_seconds",
        "tokens_per_second",
        "average_cpu_cores_used",
        "forward_passes_inferred",
        "processed_token_positions_inferred",
        "rss_before_mib",
        "rss_after_mib",
        "process_peak_rss_mib",
        "estimated_energy_kwh",
        "estimated_electricity_cost",
        "error"
    ]

    results = []
    interrupted = False

    # --------------------------------------------------------
    # Execute and save experiments
    # --------------------------------------------------------

    with (
        open(jsonl_path, "x", encoding="utf-8") as log,
        open(csv_path, "x", encoding="utf-8", newline="") as csv_file
    ):

        writer = csv.DictWriter(
            csv_file,
            fieldnames=csv_fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        csv_file.flush()

        log.write(json.dumps(metadata) + "\n")
        log.flush()

        try:

            for run_number, experiment in enumerate(plan, start=1):

                print("\n" + "=" * 60)

                print(
                    f"Run {run_number}/{len(plan)} | "
                    f"{experiment['configuration']} | "
                    f"{experiment['domain']} | "
                    f"{experiment['mode']}",
                    flush=True
                )

                print("Settings:", experiment["settings"])

                attempt_start = perf_counter()
                attempt_cpu_start = process_time()

                record = {
                    "type": "result",
                    "run": run_number,
                    **experiment
                }

                try:

                    measurements = run_one_experiment(
                        experiment,
                        model,
                        tokenizer,
                        config,
                        eos_id
                    )

                    record.update(measurements)

                except Exception as error:

                    record.update({
                        "status": "error",
                        "error": (
                            f"{type(error).__name__}: {error}"
                        ),
                        "failed_attempt_seconds": (
                            perf_counter() - attempt_start
                        ),
                        "failed_attempt_cpu_seconds": (
                            process_time() - attempt_cpu_start
                        )
                    })

                # Save complete result immediately.

                log.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

                log.flush()

                # Save numerical metrics separately.

                writer.writerow({
                    **record,
                    **experiment["settings"]
                })

                csv_file.flush()

                results.append(record)

                if record["status"] == "success":

                    print("Prompt:", record["prompt"])
                    print("Response:", record["response"])
                    print("Stop reason:", record["stop_reason"])

                    print(
                        "Generated tokens:",
                        record["generated_tokens"]
                    )

                    print(
                        "Generation seconds:",
                        round(record["generation_seconds"], 3)
                    )

                    if record["tokens_per_second"] is not None:

                        print(
                            "Tokens/sec:",
                            round(record["tokens_per_second"], 2)
                        )

                    print(
                        "Process peak RAM (MiB):",
                        round(record["process_peak_rss_mib"], 2)
                    )

                else:

                    print("Experiment failed:", record["error"])

        except KeyboardInterrupt:

            interrupted = True

            print("\nInterrupted. Completed results preserved.")

        # ----------------------------------------------------
        # Final experiment summary
        # ----------------------------------------------------

        successful = [
            result for result in results
            if result["status"] == "success"
        ]

        failed = [
            result for result in results
            if result["status"] == "error"
        ]

        total_tokens = sum(
            result["generated_tokens"]
            for result in successful
        )

        total_generation_seconds = sum(
            result["generation_seconds"]
            for result in successful
        )

        total_generation_cpu_seconds = sum(
            result["generation_cpu_seconds"]
            for result in successful
        )

        total_wall_seconds = perf_counter() - total_start

        summary = {
            "type": "summary",

            "planned_runs": len(plan),
            "recorded_runs": len(results),
            "successful_runs": len(successful),
            "failed_runs": len(failed),
            "unrecorded_runs": len(plan) - len(results),
            "interrupted": interrupted,

            "total_generated_tokens": total_tokens,

            "total_forward_passes_inferred": sum(
                result["forward_passes_inferred"]
                for result in successful
            ),

            "total_processed_positions_inferred": sum(
                result["processed_token_positions_inferred"]
                for result in successful
            ),

            "total_generation_seconds": total_generation_seconds,

            "total_generation_cpu_seconds": (
                total_generation_cpu_seconds
            ),

            "total_runner_wall_seconds": total_wall_seconds,

            "total_runner_cpu_seconds": (
                process_time() - total_cpu_start
            ),

            "aggregate_generation_tokens_per_second": (
                total_tokens / total_generation_seconds
                if total_generation_seconds > 0
                else None
            ),

            "empty_responses": sum(
                result["empty_response"]
                for result in successful
            ),

            "responses_truncated_by_limit": sum(
                result["truncated_by_limit"]
                for result in successful
            ),

            "stop_reason_counts": dict(
                Counter(
                    result["stop_reason"]
                    for result in successful
                )
            ),

            "final_memory": get_memory(),

            "whole_runner_energy_estimate": (
                estimate_energy(total_wall_seconds)
            )
        }

        log.write(json.dumps(summary) + "\n")
        log.flush()

        with open(
            summary_path,
            "x",
            encoding="utf-8"
        ) as summary_file:

            json.dump(
                summary,
                summary_file,
                indent=4
            )

    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)

    print(json.dumps(summary, indent=4))

    print("\nDetailed results:", jsonl_path)
    print("Numerical metrics:", csv_path)
    print("Experiment summary:", summary_path)


if __name__ == "__main__":
    main()
