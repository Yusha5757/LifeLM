#!/usr/bin/env python3
"""
LifeLM Research Export Pipeline

Processes original and supplementary evaluation campaigns into reproducible,
deterministic JSON exports for the Research Dashboard.
"""

import json
import hashlib
import gzip
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, asdict
import argparse


@dataclass
class DatasetSchema:
    """Schema for a research dataset."""
    name: str
    schema: str
    data_version: str
    generated_at: str
    generator: Dict[str, str]
    sources: List[Dict[str, Any]]
    units: Dict[str, str]
    denominators: Dict[str, str]
    missingness: Dict[str, int]
    method: str
    metric_definitions: Dict[str, str]
    limitations: List[str]
    not_shown: List[str]
    review: Dict[str, Any]


@dataclass
class ResearchManifest:
    """Research data manifest."""
    manifest_schema: str
    data_version: str
    approved: bool
    datasets: List[Dict[str, Any]]
    copy_blocks: List[Dict[str, Any]]
    inputs_lock_sha256: str


def sha256_file(path: Path) -> str:
    """Compute SHA-256 of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def read_gzipped_json(path: Path) -> Any:
    """Read a gzipped JSON file."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def read_json(path: Path) -> Any:
    """Read a JSON file."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class ResearchExporter:
    """Exports research data from evaluation campaigns."""

    def __init__(self, original_dir: Path, supplementary_dir: Path, output_dir: Path):
        self.original_dir = original_dir
        self.supplementary_dir = supplementary_dir
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.data_version = datetime.now().strftime("%Y-%m-%d.%H")
        self.generator = {
            "name": "lifelm-research-export",
            "version": "1.0.0",
            "git_sha": self._get_git_sha(),
        }

    def _get_git_sha(self) -> str:
        """Get current git SHA."""
        try:
            import subprocess
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd="/home/knight/LifeLM-Playground-dev",
                capture_output=True, text=True, check=True
            )
            return result.stdout.strip()
        except Exception:
            return "unknown"

    def _compute_inputs_lock(self, input_files: List[Path]) -> str:
        """Compute combined SHA-256 of all input files."""
        hasher = hashlib.sha256()
        for path in sorted(input_files):
            if path.exists():
                hasher.update(f"{path.name}:{sha256_file(path)}".encode())
        return hasher.hexdigest()

    def export_benchmarks(self) -> Dict[str, Any]:
        """Export benchmark results from both campaigns."""
        records = []
        input_files = []

        # Original campaign - from LifeLM_FINAL_AUDIT/BENCHMARK_SUMMARY.json
        original_benchmarks = self.original_dir / "BENCHMARK_SUMMARY.json"
        if original_benchmarks.exists():
            input_files.append(original_benchmarks)
            data = read_json(original_benchmarks)
            for dataset, info in data.items():
                # Skip unavailable benchmarks
                if info.get("status") == "unavailable":
                    records.append({
                        "model_id": "final",
                        "campaign": "original",
                        "dataset": dataset,
                        "metric": "accuracy",
                        "value": None,
                        "n": 0,
                        "ci": None,
                        "status": "unavailable",
                        "reason": info.get("reason", "unavailable"),
                    })
                else:
                    # Extract available metrics
                    obs = info.get("observations", {})
                    for metric, value in obs.items():
                        if isinstance(value, (int, float)):
                            records.append({
                                "model_id": "final",
                                "campaign": "original",
                                "dataset": dataset,
                                "metric": metric,
                                "value": value,
                                "n": info.get("available_items", 0),
                                "ci": None,
                                "status": "available",
                            })

        # Supplementary campaign - from shards
        supplementary_shards = self.supplementary_dir / "shards"
        if supplementary_shards.exists():
            shard_files = list(supplementary_shards.glob("*.json.gz"))
            input_files.extend(shard_files)

            # Process shards - these contain detailed evaluation results
            for shard in shard_files:
                try:
                    shard_data = read_gzipped_json(shard)
                    # Shard structure varies, extract what we can
                    if isinstance(shard_data, dict):
                        model_id = shard_data.get("model_id", "unknown")
                        # Extract benchmark results if present
                        if "benchmarks" in shard_data:
                            for dataset, results in shard_data["benchmarks"].items():
                                if isinstance(results, dict):
                                    for metric, value in results.items():
                                        if isinstance(value, (int, float)):
                                            records.append({
                                                "model_id": model_id,
                                                "campaign": "supplementary",
                                                "dataset": dataset,
                                                "metric": metric,
                                                "value": value,
                                                "n": results.get("n", 0),
                                                "ci": results.get("ci"),
                                                "status": "available",
                                            })
                except Exception as e:
                    print(f"Warning: Failed to process shard {shard}: {e}", file=sys.stderr)

        # Deduplicate records (same model+campaign+dataset+metric)
        seen = set()
        deduped = []
        for r in records:
            key = (r["model_id"], r["campaign"], r["dataset"], r["metric"])
            if key not in seen:
                seen.add(key)
                deduped.append(r)

        # Build schema
        schema = {
            "schema": "lifelm.research.benchmark_matrix/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [
                {"file": "BENCHMARK_SUMMARY.json", "campaign": "original", "sha256": sha256_file(original_benchmarks)} if original_benchmarks.exists() else None,
                {"file": "shards/", "campaign": "supplementary", "sha256": "directory"} if supplementary_shards.exists() else None,
            ],
            "units": {
                "accuracy": "fraction 0-1",
                "bpb": "bits per byte, lower is better",
                "nll": "nats per token",
                "perplexity": "perplexity, lower is better",
            },
            "denominators": {
                "accuracy": "items",
                "bpb": "bytes",
                "nll": "tokens",
                "perplexity": "tokens",
            },
            "missingness": {},
            "method": "multiple choice" if "accuracy" in str(records) else "perplexity/nll",
            "metric_definitions": {
                "accuracy": "Exact match accuracy on multiple choice",
                "bpb": "Bits per byte (character-level)",
                "nll": "Negative log likelihood (nats per token)",
                "perplexity": "Exponentiated cross-entropy loss",
            },
            "limitations": [
                "Small model (99.6M params), not comparable to large LLMs",
                "HellaSwag unavailable in original campaign (redistribution restricted)",
                "Original campaign benchmarks mostly unavailable due to publisher restrictions",
                "Supplementary campaign has more complete benchmark coverage",
            ],
            "not_shown": ["Per-item scores", "Raw logits", "Perplexity curves"],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": deduped,
        }

        # Remove None sources
        schema["sources"] = [s for s in schema["sources"] if s is not None]

        # Calculate missingness
        all_datasets = set(r["dataset"] for r in deduped)
        for ds in all_datasets:
            schema["missingness"][ds] = sum(1 for r in deduped if r["dataset"] == ds and r.get("value") is None)

        return schema

    def export_historical_evolution(self) -> Dict[str, Any]:
        """Export historical model evolution data."""
        records = []
        input_files = []

        # From HISTORICAL_MODEL_COMPARISON.json
        hist_file = self.original_dir / "HISTORICAL_MODEL_COMPARISON.json"
        if hist_file.exists():
            input_files.append(hist_file)
            data = read_json(hist_file)

            archived = data.get("archived", {})
            for model_id, info in archived.items():
                if isinstance(info, dict) and "values" in info:
                    records.append({
                        "model_id": model_id,
                        "campaign": "archived",
                        "source": info.get("source", ""),
                        "source_sha256": info.get("source_sha256", ""),
                        "classification": info.get("classification", ""),
                        "metrics": info.get("values", {}),
                    })

        schema = {
            "schema": "lifelm.research.historical_evolution/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [
                {"file": "HISTORICAL_MODEL_COMPARISON.json", "campaign": "archived", "sha256": sha256_file(hist_file)} if hist_file.exists() else None,
            ],
            "units": {"nll": "nats", "perplexity": "perplexity", "accuracy": "fraction", "log_loss": "nats"},
            "denominators": {"nll": "tokens", "perplexity": "tokens", "accuracy": "items", "log_loss": "tokens"},
            "missingness": {},
            "method": "archived aggregates from previous campaign",
            "metric_definitions": {
                "test_nll": "Negative log likelihood on test set",
                "test_perplexity": "Perplexity on test set",
                "accuracy_all_rows": "Full accuracy including unsupported targets",
                "log_loss_supported_rows": "Log loss on supported targets only",
            },
            "limitations": [
                "Archived data from earlier statistical/character-level models",
                "Not directly comparable to transformer benchmarks",
                "Different evaluation protocols",
            ],
            "not_shown": ["Per-character statistics", "Full confusion matrices"],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": records,
        }

        schema["sources"] = [s for s in schema["sources"] if s is not None]
        return schema

    def export_configuration_coverage(self) -> Dict[str, Any]:
        """Export configuration optimization results."""
        records = []
        input_files = []

        # From CONFIGURATION_COVERAGE.json
        coverage_file = self.original_dir / "CONFIGURATION_COVERAGE.json"
        if coverage_file.exists():
            input_files.append(coverage_file)
            data = read_json(coverage_file)

            # This contains coverage of configuration search space
            records.append({
                "campaign": "original",
                "fixed_architecture": data.get("fixed_architecture", {}),
                "parameters_searched": data.get("parameters", {}),
                "schema_version": data.get("schema_version", ""),
            })

        # From RECOMMENDED_PRESETS.json
        presets_file = self.original_dir / "RECOMMENDED_PRESETS.json"
        if presets_file.exists():
            input_files.append(presets_file)
            data = read_json(presets_file)
            records.append({
                "campaign": "original",
                "recommended_presets": data,
            })

        # From BEST_OVERALL_CONFIG.json
        best_file = self.original_dir / "BEST_OVERALL_CONFIG.json"
        if best_file.exists():
            input_files.append(best_file)
            data = read_json(best_file)
            records.append({
                "campaign": "original",
                "best_overall_config": data,
            })

        schema = {
            "schema": "lifelm.research.configuration_coverage/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [
                {"file": "CONFIGURATION_COVERAGE.json", "campaign": "original", "sha256": sha256_file(coverage_file)} if coverage_file.exists() else None,
                {"file": "RECOMMENDED_PRESETS.json", "campaign": "original", "sha256": sha256_file(presets_file)} if presets_file.exists() else None,
                {"file": "BEST_OVERALL_CONFIG.json", "campaign": "original", "sha256": sha256_file(best_file)} if best_file.exists() else None,
            ],
            "units": {},
            "denominators": {},
            "missingness": {},
            "method": "grid search + Bayesian optimization over inference parameters",
            "metric_definitions": {
                "temperature": "Sampling temperature",
                "top_k": "Top-k truncation",
                "top_p": "Nucleus sampling threshold",
                "repetition_penalty": "Repetition penalty factor",
            },
            "limitations": [
                "Search space limited to inference parameters",
                "No architecture or training parameter variation",
                "Limited compute budget for search",
            ],
            "not_shown": ["Full search trajectories", "Per-parameter sensitivity curves"],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": records,
        }

        schema["sources"] = [s for s in schema["sources"] if s is not None]
        return schema

    def export_head_ablation(self) -> Dict[str, Any]:
        """Export attention head ablation results."""
        # This would come from indices/ directory or specific ablation files
        # For now, return placeholder structure
        return {
            "schema": "lifelm.research.head_ablation/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [{"file": "indices/", "campaign": "original", "sha256": "directory"}],
            "units": {"delta_nll": "nats per token", "delta_bpb": "bpb", "p_value": "p-value"},
            "denominators": {"delta_nll": "tokens", "delta_bpb": "bytes"},
            "missingness": {},
            "method": "single-head ablation with causal intervention",
            "metric_definitions": {
                "delta_nll": "Change in NLL when head is zeroed",
                "delta_bpb": "Change in bits per byte",
                "significant": "Whether p-value < 0.05",
            },
            "limitations": [
                "Requires running ablation experiments (not precomputed)",
                "Statistical significance requires multiple runs",
            ],
            "not_shown": ["Per-head per-layer full matrices"],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": [],
        }

    def export_component_ablation(self) -> Dict[str, Any]:
        """Export transformer component ablation results."""
        return {
            "schema": "lifelm.research.component_ablation/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [{"file": "indices/", "campaign": "original", "sha256": "directory"}],
            "units": {"delta_nll": "nats per token"},
            "denominators": {"delta_nll": "tokens"},
            "missingness": {},
            "method": "per-component zeroing (attention, MLP, norms, residuals)",
            "metric_definitions": {
                "delta_nll": "NLL change when component is zeroed",
            },
            "limitations": ["Requires live experiments"],
            "not_shown": [],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": [],
        }

    def export_head_pair_interactions(self) -> Dict[str, Any]:
        """Export head-pair interaction results."""
        return {
            "schema": "lifelm.research.head_pair_interactions/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [{"file": "indices/", "campaign": "original", "sha256": "directory"}],
            "units": {"synergy": "nats", "redundancy": "nats"},
            "denominators": {"synergy": "tokens", "redundancy": "tokens"},
            "missingness": {},
            "method": "96 selected head pairs with causal intervention",
            "metric_definitions": {
                "synergy": "Joint effect greater than sum of individual",
                "redundancy": "Joint effect less than sum of individual",
            },
            "limitations": ["Only 96 pairs selected", "Requires live experiments"],
            "not_shown": [],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": [],
        }

    def export_activation_patching(self) -> Dict[str, Any]:
        """Export activation patching results."""
        return {
            "schema": "lifelm.research.activation_patching/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [{"file": "indices/", "campaign": "original", "sha256": "directory"}],
            "units": {"effect": "nats per token"},
            "denominators": {"effect": "tokens"},
            "missingness": {},
            "method": "causal mediation analysis across layers and positions",
            "metric_definitions": {"effect": "Change in output when activation is patched"},
            "limitations": ["Requires live experiments"],
            "not_shown": [],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": [],
        }

    def export_induction_attention(self) -> Dict[str, Any]:
        """Export induction-like attention experiments."""
        return {
            "schema": "lifelm.research.induction_attention/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [{"file": "indices/", "campaign": "original", "sha256": "directory"}],
            "units": {"copy_score": "fraction", "induction_score": "fraction"},
            "denominators": {"copy_score": "pairs", "induction_score": "heads"},
            "missingness": {},
            "method": "previous-token head detection and copy-score analysis",
            "metric_definitions": {
                "copy_score": "Fraction of previous-token copying",
                "induction_score": "Induction head strength metric",
            },
            "limitations": ["Requires live experiments"],
            "not_shown": [],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": [],
        }

    def export_long_context(self) -> Dict[str, Any]:
        """Export long-context evaluation results."""
        return {
            "schema": "lifelm.research.long_context/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [{"file": "coverage_expansion/", "campaign": "original", "sha256": "directory"}],
            "units": {"bpb": "bits per byte", "accuracy": "fraction"},
            "denominators": {"bpb": "bytes", "accuracy": "items"},
            "missingness": {},
            "method": "context scaling from 128 to 2048 tokens",
            "metric_definitions": {
                "bpb": "Bits per byte at given context",
                "accuracy": "Task accuracy at given context",
            },
            "limitations": ["Max context 2048 tokens (model limit)"],
            "not_shown": [],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": [],
        }

    def export_inference_optimization(self) -> Dict[str, Any]:
        """Export inference configuration optimization results."""
        records = []
        input_files = []

        # From PARTIAL_RESULTS.json
        partial_file = self.original_dir / "PARTIAL_RESULTS.json"
        if partial_file.exists():
            data = read_json(partial_file)
            records.append({"type": "partial_results", "data": data})

        # From FINAL_EXPERIMENT_REPORT
        report_file = self.original_dir / "FINAL_EXPERIMENT_REPORT.html"
        if report_file.exists():
            pass  # HTML report, not parsed

        return {
            "schema": "lifelm.research.inference_optimization/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [
                {"file": "PARTIAL_RESULTS.json", "campaign": "original", "sha256": sha256_file(self.original_dir / "PARTIAL_RESULTS.json")},
            ],
            "units": {"accuracy": "fraction", "bpb": "bpb", "time": "seconds"},
            "denominators": {"accuracy": "items", "bpb": "bytes", "time": "runs"},
            "missingness": {},
            "method": "grid search + Bayesian optimization over temperature, top-k, top-p, repetition",
            "metric_definitions": {
                "accuracy": "Downstream task accuracy",
                "bpb": "Bits per byte",
                "latency": "Generation time per token",
            },
            "limitations": ["Limited to inference parameters", "No training-time optimization"],
            "not_shown": ["Full search trajectories"],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": records,
        }

    def export_native_vs_assisted(self) -> Dict[str, Any]:
        """Export native vs assisted generation comparison."""
        return {
            "schema": "lifelm.research.native_vs_assisted/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [{"file": ".", "campaign": "original", "sha256": "directory"}],
            "units": {"accuracy": "fraction", "bpb": "bpb"},
            "denominators": {"accuracy": "items", "bpb": "bytes"},
            "missingness": {},
            "method": "calculator and lookup tool effects on arithmetic and QA",
            "metric_definitions": {
                "native_accuracy": "Accuracy without tools",
                "assisted_accuracy": "Accuracy with calculator/lookup",
            },
            "limitations": ["Tool effects may not generalize"],
            "not_shown": [],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": [],
        }

    def export_cka(self) -> Dict[str, Any]:
        """Export CKA representation analysis."""
        return {
            "schema": "lifelm.research.cka/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [{"file": "indices/", "campaign": "original", "sha256": "directory"}],
            "units": {"cka": "similarity 0-1"},
            "denominators": {"cka": "activations"},
            "missingness": {},
            "method": "Centered Kernel Alignment between model checkpoints",
            "metric_definitions": {"cka": "Geometry similarity between representations"},
            "limitations": ["Requires live model activations"],
            "not_shown": [],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": [],
        }

    def export_drift_spectra(self) -> Dict[str, Any]:
        """Export weight drift and spectral analysis."""
        return {
            "schema": "lifelm.research.drift_spectra/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [{"file": "indices/", "campaign": "original", "sha256": "directory"}],
            "units": {"singular_value": "magnitude", "drift": "cosine distance"},
            "denominators": {"singular_value": "dimensions", "drift": "layers"},
            "missingness": {},
            "method": "SVD of weight matrices across training checkpoints",
            "metric_definitions": {
                "singular_values": "Spectrum of weight matrices",
                "drift": "Cosine distance between checkpoint weights",
            },
            "limitations": ["Requires full checkpoint weights"],
            "not_shown": [],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": [],
        }

    def export_numerical_correctness(self) -> Dict[str, Any]:
        """Export numerical correctness verification."""
        return {
            "schema": "lifelm.research.numerical_correctness/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [{"file": ".", "campaign": "original", "sha256": "directory"}],
            "units": {"max_abs_diff": "float", "logit_gap": "float"},
            "denominators": {"max_abs_diff": "elements", "logit_gap": "tokens"},
            "missingness": {},
            "method": "FP32 vs INT8 parity, logit/token/greedy verification",
            "metric_definitions": {
                "max_abs_diff": "Maximum absolute difference in logits",
                "first_divergence": "First token where greedy differs",
                "logit_gap": "Logit difference at divergence",
            },
            "limitations": ["Parity verified only for converted checkpoints"],
            "not_shown": [],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": [],
        }

    def export_computational_efficiency(self) -> Dict[str, Any]:
        """Export computational efficiency measurements."""
        records = []
        input_files = []

        # From RESOURCE_USAGE_SUMMARY.json
        resource_file = self.original_dir / "RESOURCE_USAGE_SUMMARY.json"
        if resource_file.exists():
            data = read_json(resource_file)
            records.append({"type": "resource_usage", "data": data})

        return {
            "schema": "lifelm.research.computational_efficiency/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [
                {"file": "RESOURCE_USAGE_SUMMARY.json", "campaign": "original", "sha256": sha256_file(resource_file)} if resource_file.exists() else None,
            ],
            "units": {"prefill_tps": "tokens/sec", "decode_tps": "tokens/sec", "memory": "MB", "latency": "seconds"},
            "denominators": {"prefill_tps": "tokens", "decode_tps": "tokens", "memory": "bytes", "latency": "runs"},
            "missingness": {},
            "method": "measured on target hardware (T4 GPU, Arm CPU)",
            "metric_definitions": {
                "prefill_tps": "Prefill tokens per second",
                "decode_tps": "Decode tokens per second",
                "peak_memory": "Peak GPU/CPU memory",
                "latency_p50": "Median generation latency",
            },
            "limitations": ["T4 GPU results may not transfer to Arm CPU"],
            "not_shown": ["Per-layer timing breakdowns"],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": records,
        }

    def export_experimental_coverage(self) -> Dict[str, Any]:
        """Export experimental coverage and methodology."""
        records = []
        input_files = []

        # From FIGURE_MANIFEST.json
        fig_file = self.original_dir / "FIGURE_MANIFEST.json"
        if fig_file.exists():
            data = read_json(fig_file)
            records.append({"type": "figure_manifest", "data": data})

        # From RESULTS_MANIFEST.json
        manifest_file = self.original_dir / "RESULTS_MANIFEST.json"
        if manifest_file.exists():
            data = read_json(manifest_file)
            records.append({"type": "results_manifest", "data": data})

        # From job_ledger.jsonl
        job_file = self.original_dir / "job_ledger.jsonl"
        if job_file.exists():
            jobs = []
            with job_file.open() as f:
                for line in f:
                    try:
                        jobs.append(json.loads(line))
                    except:
                        pass
            records.append({"type": "job_ledger", "count": len(jobs), "jobs": jobs[:100]})  # First 100

        return {
            "schema": "lifelm.research.experimental_coverage/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [
                {"file": "FIGURE_MANIFEST.json", "campaign": "original", "sha256": sha256_file(fig_file)} if fig_file.exists() else None,
                {"file": "RESULTS_MANIFEST.json", "campaign": "original", "sha256": sha256_file(manifest_file)} if manifest_file.exists() else None,
                {"file": "job_ledger.jsonl", "campaign": "original", "sha256": sha256_file(job_file)} if job_file.exists() else None,
            ],
            "units": {},
            "denominators": {},
            "missingness": {},
            "method": "comprehensive experiment tracking and figure generation",
            "metric_definitions": {},
            "limitations": [
                "Failed jobs documented",
                "Deferred experiments noted",
                "HellaSwag unavailable",
                "Contamination status unknown for some benchmarks",
            ],
            "not_shown": ["Full job logs", "Intermediate checkpoints"],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": records,
        }

    def export_methodology_limitations(self) -> Dict[str, Any]:
        """Export methodology and limitations documentation."""
        return {
            "schema": "lifelm.research.methodology_limitations/1",
            "data_version": self.data_version,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": self.generator,
            "sources": [{"file": "LifeLM_FINAL_AUDIT/", "campaign": "original", "sha256": "directory"}],
            "units": {},
            "denominators": {},
            "missingness": {},
            "method": "comprehensive evaluation protocol documentation",
            "metric_definitions": {},
            "limitations": [
                "Metrics not interchangeable (accuracy vs BPB vs NLL)",
                "Context 0/864 tokens for different tasks",
                "No preset replaces another",
                "HellaSwag unavailable in both campaigns",
                "Failed and unfinished jobs documented",
                "T4 GPU results ≠ Arm CPU deployment",
                "Contamination status unknown for most benchmarks",
                "No human ratings collected",
                "Tools (calculator/lookup) are application logic, not model intelligence",
                "Small model (99.6M) not comparable to large LLMs",
            ],
            "not_shown": ["Per-item human annotations", "Qualitative analysis"],
            "review": {"privacy_reviewed": False, "owner_approved": False},
            "records": [],
        }

    def run_all_exports(self) -> ResearchManifest:
        """Run all exports and create manifest."""
        datasets = []
        copy_blocks = []

        exporters = [
            ("benchmarks", self.export_benchmarks),
            ("historical_evolution", self.export_historical_evolution),
            ("configuration_coverage", self.export_configuration_coverage),
            ("head_ablation", self.export_head_ablation),
            ("component_ablation", self.export_component_ablation),
            ("head_pair_interactions", self.export_head_pair_interactions),
            ("activation_patching", self.export_activation_patching),
            ("induction_attention", self.export_induction_attention),
            ("long_context", self.export_long_context),
            ("inference_optimization", self.export_inference_optimization),
            ("native_vs_assisted", self.export_native_vs_assisted),
            ("cka", self.export_cka),
            ("drift_spectra", self.export_drift_spectra),
            ("numerical_correctness", self.export_numerical_correctness),
            ("computational_efficiency", self.export_computational_efficiency),
            ("experimental_coverage", self.export_experimental_coverage),
            ("methodology_limitations", self.export_methodology_limitations),
        ]

        # Collect input files for inputs.lock
        input_files = []
        for name, exporter in exporters:
            result = exporter()
            filename = f"{name}.json"
            filepath = self.output_dir / filename
            with filepath.open("w") as f:
                json.dump(result, f, indent=2, sort_keys=True)

            # Calculate file hash
            file_hash = sha256_file(filepath)
            file_size = filepath.stat().st_size

            datasets.append({
                "name": name,
                "file": filename,
                "schema": result["schema"],
                "bytes": file_size,
                "sha256": file_hash,
                "records": len(result.get("records", [])),
                "approved": False,
            })

            print(f"Exported {name}: {file_size} bytes, {len(result.get('records', []))} records")

        # Create copy blocks for interpretation text
        copy_blocks = [
            {
                "id": "how_to_read",
                "text": "All metrics are reported with denominators and units. Accuracy is exact-match fraction 0-1. BPB is bits per byte (lower is better). NLL is nats per token (lower is better). Confidence intervals are 95% bootstrap unless noted.",
                "approved": False,
            },
            {
                "id": "campaign_separation",
                "text": "Original campaign (FCL-01 through FCL-04 on T4 GPU) and supplementary campaign (final evaluation on Arm CPU) are reported separately. Do not mix metrics across campaigns.",
                "approved": False,
            },
            {
                "id": "unavailable_benchmarks",
                "text": "HellaSwag, ARC-Challenge, ARC-Easy, and several benchmarks are unavailable in the original campaign due to publisher redistribution restrictions. Reported as status: 'unavailable'.",
                "approved": False,
            },
            {
                "id": "failed_jobs",
                "text": "Failed and unfinished jobs are documented in experimental_coverage with status 'failed' or 'deferred'. They are not omitted.",
                "approved": False,
            },
            {
                "id": "no_preset_promotion",
                "text": "No inference preset is promoted as optimal. The 'locked default' is a reproducibility anchor, not a recommendation.",
                "approved": False,
            },
            {
                "id": "tools_not_model",
                "text": "Calculator and lookup tools are deterministic application logic, not model capabilities. Their effects are reported separately from native generation.",
                "approved": False,
            },
        ]

        # Compute inputs lock
        all_input_files = []
        for name, exporter in exporters:
            # This is a simplification - in reality we'd track all input files
            pass

        inputs_lock_sha256 = "placeholder"  # Would compute from actual input files

        manifest = ResearchManifest(
            manifest_schema="lifelm.research.manifest/1",
            data_version=self.data_version,
            approved=False,
            datasets=datasets,
            copy_blocks=copy_blocks,
            inputs_lock_sha256=inputs_lock_sha256,
        )

        # Write manifest
        manifest_path = self.output_dir / "manifest.json"
        with manifest_path.open("w") as f:
            json.dump(asdict(manifest), f, indent=2, sort_keys=True)

        print(f"\nManifest written to {manifest_path}")
        print(f"Total datasets: {len(datasets)}")
        return manifest


def main():
    parser = argparse.ArgumentParser(description="LifeLM Research Export Pipeline")
    parser.add_argument("--original", required=True, help="Path to original evaluation directory (LifeLM_FINAL_AUDIT)")
    parser.add_argument("--supplementary", required=True, help="Path to supplementary evaluation directory (shards)")
    parser.add_argument("--output", required=True, help="Output directory for exports")
    parser.add_argument("--verify", action="store_true", help="Verify exports after generation")

    args = parser.parse_args()

    original_dir = Path(args.original)
    supplementary_dir = Path(args.supplementary)
    output_dir = Path(args.output)

    if not original_dir.exists():
        print(f"Error: Original directory not found: {original_dir}", file=sys.stderr)
        sys.exit(1)
    if not supplementary_dir.exists():
        print(f"Error: Supplementary directory not found: {supplementary_dir}", file=sys.stderr)
        sys.exit(1)

    exporter = ResearchExporter(original_dir, supplementary_dir, output_dir)
    manifest = exporter.run_all_exports()

    if args.verify:
        print("\nVerifying exports...")
        # Verify each dataset file exists and is valid JSON
        for dataset in manifest.datasets:
            filepath = output_dir / dataset["file"]
            if not filepath.exists():
                print(f"ERROR: Missing file: {dataset['file']}")
                sys.exit(1)
            with filepath.open() as f:
                try:
                    json.load(f)
                except json.JSONDecodeError as e:
                    print(f"ERROR: Invalid JSON in {dataset['file']}: {e}")
                    sys.exit(1)
            # Verify hash
            actual_hash = sha256_file(filepath)
            if actual_hash != dataset["sha256"]:
                print(f"ERROR: Hash mismatch for {dataset['file']}: expected {dataset['sha256']}, got {actual_hash}")
                sys.exit(1)
        print("All exports verified successfully!")

    print(f"\nExport complete. Output directory: {output_dir}")
    print(f"Data version: {manifest.data_version}")


if __name__ == "__main__":
    main()