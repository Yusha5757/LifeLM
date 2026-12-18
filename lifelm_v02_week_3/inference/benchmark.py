#!/usr/bin/env python3
"""
LifeLM v0.2 - Benchmark Script

Runs final experiments, benchmarking and verification of the integrated application.
"""

import json
import time
import resource
import statistics
from pathlib import Path
from typing import Dict, Any, List

import torch

from lifelm_v02_week_3.inference.load_model import load_model, DEFAULT_MODEL
from lifelm_v02_week_3.inference.engine import generate_text, LENGTH_PROFILES
from lifelm_v02_week_3.inference.calculator import calculate, CalculatorConfig
from lifelm_v02_week_3.inference.routing import route_input, RoutingConfig
from lifelm_v02_week_3.inference.lookup import lookup, DocumentIndex, load_synthetic_fixture, LookupConfig
from lifelm_v02_week_3.inference.context import ConversationHistory, ConversationConfig
from lifelm_v02_week_3.inference.cpu_runtime import configure_cpu_threads, measure_text_generation


def get_peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def benchmark_model_loading(model_id: str, device: str = "cpu") -> Dict[str, Any]:
    """Benchmark model loading time."""
    times = []
    for _ in range(3):
        start = time.perf_counter()
        model, tokenizer, config, eos_token_id, metadata = load_model(model_id=model_id, device=device)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
    return {
        "model_id": model_id,
        "load_times": times,
        "mean_load_time": statistics.mean(times),
        "min_load_time": min(times),
        "max_load_time": max(times),
        "peak_rss_mib": get_peak_rss_mib(),
    }


def benchmark_generation(
    model,
    tokenizer,
    config,
    eos_token_id,
    prompt: str,
    gen_options: Dict[str, Any],
    n_runs: int = 5,
) -> Dict[str, Any]:
    """Benchmark text generation."""
    prompt_ids = tokenizer.encode(prompt).ids
    gen_options = {
        **gen_options,
        "prompt_ids": prompt_ids,
        "tokenizer": tokenizer,
    }

    results = []
    for _ in range(n_runs):
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        text, generated_ids, reason, metrics = measure_text_generation(
            model=model,
            **gen_options
        )
        results.append({
            "text": text,
            "generated_tokens": len(generated_ids),
            "reason": reason,
            "total_seconds": metrics["total_seconds"],
            "ttft_seconds": metrics["ttft_seconds"],
            "tokens_per_second": metrics["tokens_per_second"],
            "peak_rss_mib": metrics["peak_rss_mib"],
        })

    return {
        "prompt": prompt,
        "prompt_tokens": len(prompt_ids),
        "runs": results,
        "mean_total_seconds": statistics.mean(r["total_seconds"] for r in results),
        "mean_ttft_seconds": statistics.mean(r["ttft_seconds"] for r in results if r["ttft_seconds"]),
        "mean_tokens_per_second": statistics.mean(r["tokens_per_second"] for r in results if r["tokens_per_second"]),
        "mean_peak_rss_mib": statistics.mean(r["peak_rss_mib"] for r in results),
    }


def benchmark_calculator(expressions: List[str], n_runs: int = 10) -> Dict[str, Any]:
    """Benchmark calculator."""
    calc_config = CalculatorConfig()
    results = {}
    for expr in expressions:
        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            result = calculate(expr, calc_config)
            elapsed = time.perf_counter() - start
            times.append(elapsed)
        results[expr] = {
            "mean_time": statistics.mean(times),
            "min_time": min(times),
            "max_time": max(times),
            "result": result.to_dict(),
        }
    return results


def benchmark_lookup(queries: List[str], n_runs: int = 5) -> Dict[str, Any]:
    """Benchmark lookup."""
    lookup_config = LookupConfig()
    index = DocumentIndex(lookup_config)
    fixture_chunks = load_synthetic_fixture()
    for chunk in fixture_chunks:
        index.chunks.append(chunk)
        index.document_texts.append(chunk["text"])
        index.source_paths.append(chunk["source"])
    index._built = True

    results = {}
    for query in queries:
        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            result = lookup(query, index=index)
            elapsed = time.perf_counter() - start
            times.append(elapsed)
        results[query] = {
            "mean_time": statistics.mean(times),
            "min_time": min(times),
            "max_time": max(times),
            "result": result.to_dict(),
        }
    return results


def benchmark_routing(inputs: List[str], n_runs: int = 10) -> Dict[str, Any]:
    """Benchmark routing."""
    routing_config = RoutingConfig()
    calc_config = CalculatorConfig()
    results = {}
    for inp in inputs:
        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            decision = route_input(inp, routing_config, calc_config)
            elapsed = time.perf_counter() - start
            times.append(elapsed)
        results[inp] = {
            "mean_time": statistics.mean(times),
            "min_time": min(times),
            "max_time": max(times),
            "route": decision.route.value,
        }
    return results


def run_native_vs_optimized_comparison():
    """Compare native vs optimized generation."""
    print("Running native vs optimized comparison...")
    
    model, tokenizer, config, eos_token_id, metadata = load_model(model_id="fcl03_final")
    
    prompts = [
        "What is gradient descent?",
        "Explain the 3 main types of machine learning.",
        "Hello, how are you?",
        "What is backpropagation?",
        "A tensor is a multidimensional array used in machine learning.",
    ]
    
    gen_options_base = {
        "context_length": 2048,
        "eos_id": eos_token_id,
        "max_new_tokens": 96,
        "temperature": 0.0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        "repetition_window": 64,
        "seed": 42,
        "device": "cpu",
        "vocab_size": tokenizer.get_vocab_size(),
        "use_optimized": False,
    }
    
    gen_options_optimized = {**gen_options_base, "use_optimized": True}
    
    results = {}
    for prompt in prompts:
        prompt_ids = tokenizer.encode(prompt).ids
        
        # Native (uncached)
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        text_native, ids_native, reason_native, metrics_native = measure_text_generation(
            model=model,
            prompt_ids=prompt_ids,
            tokenizer=tokenizer,
            **gen_options_base
        )
        
        # Optimized (cached)
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        text_opt, ids_opt, reason_opt, metrics_opt = measure_text_generation(
            model=model,
            prompt_ids=prompt_ids,
            tokenizer=tokenizer,
            **gen_options_optimized
        )
        
        results[prompt] = {
            "native": {
                "text": text_native,
                "generated_tokens": len(ids_native),
                "reason": reason_native,
                "total_seconds": metrics_native["total_seconds"],
                "ttft_seconds": metrics_native["ttft_seconds"],
                "tokens_per_second": metrics_native["tokens_per_second"],
                "peak_rss_mib": metrics_native["peak_rss_mib"],
            },
            "optimized": {
                "text": text_opt,
                "generated_tokens": len(ids_opt),
                "reason": reason_opt,
                "total_seconds": metrics_opt["total_seconds"],
                "ttft_seconds": metrics_opt["ttft_seconds"],
                "tokens_per_second": metrics_opt["tokens_per_second"],
                "peak_rss_mib": metrics_opt["peak_rss_mib"],
            },
            "speedup": metrics_native["total_seconds"] / metrics_opt["total_seconds"] if metrics_opt["total_seconds"] > 0 else 0,
            "output_match": text_native == text_opt,
        }
    
    return results


def run_tool_enhanced_comparison():
    """Compare native LifeLM against tool-enhanced application."""
    print("Running tool-enhanced comparison...")
    
    model, tokenizer, config, eos_token_id, metadata = load_model(model_id="fcl03_final")
    
    # Calculator test cases
    calc_cases = [
        "25*4",
        "75% of 4200",
        "sqrt(81)",
        "3/4+5/6",
        "0.1+0.2",
    ]
    
    # Lookup test cases
    lookup_cases = [
        "What is the learning rate for Adam?",
        "How many layers does the transformer have?",
        "What is the vocabulary size?",
        "What room do Fenlow and Ospen share?",
        "What is the conference fee?",
        "What is the fee for the workshop?",
        "Who is the president?",
    ]
    
    # Native generation test cases
    native_cases = [
        "What is gradient descent?",
        "Explain backpropagation.",
        "What are the 3 main types of machine learning?",
    ]
    
    calc_config = CalculatorConfig()
    lookup_config = LookupConfig()
    index = DocumentIndex(lookup_config)
    fixture_chunks = load_synthetic_fixture()
    for chunk in fixture_chunks:
        index.chunks.append(chunk)
        index.document_texts.append(chunk["text"])
        index.source_paths.append(chunk["source"])
    index._built = True
    
    routing_config = RoutingConfig()
    
    calc_results = {}
    for expr in calc_cases:
        # Native
        gen_options = {
            "context_length": 2048,
            "eos_id": eos_token_id,
            "max_new_tokens": 96,
            "temperature": 0.0,
            "top_p": 1.0,
            "repetition_penalty": 1.12,
            "repetition_window": 64,
            "seed": 42,
            "device": "cpu",
            "vocab_size": tokenizer.get_vocab_size(),
            "use_optimized": True,
        }
        prompt = f"Calculate {expr}"
        prompt_ids = tokenizer.encode(prompt).ids
        text_native, _, _, _ = measure_text_generation(
            model=model,
            prompt_ids=prompt_ids,
            tokenizer=tokenizer,
            **gen_options
        )
        
        # Calculator
        calc_result = calculate(expr, calc_config)
        
        calc_results[expr] = {
            "native_response": text_native,
            "calculator_result": calc_result.to_dict(),
            "calculator_correct": not calc_result.is_error(),
        }
    
    lookup_results = {}
    for query in lookup_cases:
        # Native
        prompt = f"Question: {query}\nAnswer:"
        prompt_ids = tokenizer.encode(prompt).ids
        text_native, _, _, _ = measure_text_generation(
            model=model,
            prompt_ids=prompt_ids,
            tokenizer=tokenizer,
            **gen_options
        )
        
        # Lookup
        lookup_result = lookup(query, index=index)
        
        lookup_results[query] = {
            "native_response": text_native,
            "lookup_result": lookup_result.to_dict(),
            "lookup_status": lookup_result.status.value,
        }
    
    native_results = {}
    for prompt in native_cases:
        prompt_ids = tokenizer.encode(prompt).ids
        text_native, _, _, _ = measure_text_generation(
            model=model,
            prompt_ids=prompt_ids,
            tokenizer=tokenizer,
            **gen_options
        )
        native_results[prompt] = {
            "native_response": text_native,
        }
    
    return {
        "calculator": calc_results,
        "lookup": lookup_results,
        "native_generation": native_results,
    }


def run_performance_benchmark():
    """Run performance benchmark."""
    print("Running performance benchmark...")
    
    model, tokenizer, config, eos_token_id, metadata = load_model(model_id="fcl03_final")
    
    # Test cases with varying prompt lengths
    test_cases = [
        ("short", "What is a tensor?", 96),
        ("medium", "Explain gradient descent in detail. " * 20, 96),
        ("long", "Explain transformer architecture. " * 50, 96),
    ]
    
    gen_options_base = {
        "context_length": 2048,
        "eos_id": eos_token_id,
        "temperature": 0.0,
        "top_p": 1.0,
        "repetition_penalty": 1.12,
        "repetition_window": 64,
        "seed": 42,
        "device": "cpu",
        "vocab_size": tokenizer.get_vocab_size(),
        "use_optimized": True,
    }
    
    results = {}
    for name, prompt, max_tokens in test_cases:
        gen_options = {**gen_options_base, "max_new_tokens": max_tokens}
        prompt_ids = tokenizer.encode(prompt).ids
        
        # Run 3 times
        times = []
        ttfts = []
        token_counts = []
        rss_values = []
        
        for _ in range(3):
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            text, generated_ids, reason, metrics = measure_text_generation(
                model=model,
                prompt_ids=prompt_ids,
                tokenizer=tokenizer,
                **gen_options
            )
            times.append(metrics["total_seconds"])
            if metrics["ttft_seconds"]:
                ttfts.append(metrics["ttft_seconds"])
            token_counts.append(len(generated_ids))
            rss_values.append(metrics["peak_rss_mib"])
        
        results[name] = {
            "prompt_tokens": len(prompt_ids),
            "mean_total_seconds": statistics.mean(times),
            "mean_ttft_seconds": statistics.mean(ttfts) if ttfts else None,
            "mean_generated_tokens": statistics.mean(token_counts),
            "mean_tokens_per_second": statistics.mean(token_counts) / statistics.mean(times) if times else 0,
            "mean_peak_rss_mib": statistics.mean(rss_values),
        }
    
    return results


def main():
    print("=" * 60)
    print("LifeLM v0.2 - Final Benchmark Suite")
    print("=" * 60)
    
    benchmark_results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": {
            "cpu": "AMD Ryzen 7 PRO 5850U",
            "torch_version": torch.__version__,
            "python_version": "3.12",
        },
    }
    
    # 1. Model loading benchmark
    print("\n1. Model Loading Benchmark")
    benchmark_results["model_loading"] = {}
    for model_id in ["fcl03_final", "fcl03_s075"]:
        result = benchmark_model_loading(model_id)
        benchmark_results["model_loading"][model_id] = result
        print(f"  {model_id}: {result['mean_load_time']:.3f}s (peak RSS: {result['peak_rss_mib']:.1f} MiB)")
    
    # 2. Calculator benchmark
    print("\n2. Calculator Benchmark")
    calc_exprs = ["2+3*4", "75% of 4200", "sqrt(81)", "3/4+5/6", "0.1+0.2", "2^3^2"]
    benchmark_results["calculator"] = benchmark_calculator(calc_exprs)
    for expr, res in benchmark_results["calculator"].items():
        print(f"  {expr}: {res['mean_time']*1000:.2f}ms -> {res['result']['formatted_output'].split(chr(10))[0]}")
    
    # 3. Lookup benchmark
    print("\n3. Lookup Benchmark")
    lookup_queries = [
        "What is the learning rate for Adam?",
        "How many layers does the transformer have?",
        "What is the vocabulary size?",
        "What room do Fenlow and Ospen share?",
        "What is the conference fee?",
    ]
    benchmark_results["lookup"] = benchmark_lookup(lookup_queries)
    for query, res in benchmark_results["lookup"].items():
        print(f"  {query}: {res['mean_time']*1000:.2f}ms -> {res['result']['status']}")
    
    # 4. Routing benchmark
    print("\n4. Routing Benchmark")
    routing_inputs = [
        "25*4",
        "/calc 2+3",
        "/lookup gradient descent",
        "What is backpropagation?",
        "Explain machine learning",
    ]
    benchmark_results["routing"] = benchmark_routing(routing_inputs)
    for inp, res in benchmark_results["routing"].items():
        print(f"  {inp}: {res['mean_time']*1000:.2f}ms -> {res['route']}")
    
    # 5. Native vs Optimized comparison
    print("\n5. Native vs Optimized Comparison")
    native_opt_results = run_native_vs_optimized_comparison()
    benchmark_results["native_vs_optimized"] = native_opt_results
    for prompt, res in native_opt_results.items():
        print(f"  '{prompt[:40]}...': native={res['native']['total_seconds']:.3f}s, opt={res['optimized']['total_seconds']:.3f}s, speedup={res['speedup']:.2f}x, match={res['output_match']}")
    
    # 6. Tool-enhanced comparison
    print("\n6. Tool-Enhanced Comparison")
    tool_results = run_tool_enhanced_comparison()
    benchmark_results["tool_enhanced"] = tool_results
    print("  Calculator tests:")
    for expr, res in tool_results["calculator"].items():
        print(f"    {expr}: calc_correct={res['calculator_correct']}")
    print("  Lookup tests:")
    for query, res in tool_results["lookup"].items():
        print(f"    {query}: status={res['lookup_status']}")
    
    # 7. Performance benchmark
    print("\n7. Performance Benchmark")
    perf_results = run_performance_benchmark()
    benchmark_results["performance"] = perf_results
    for name, res in perf_results.items():
        print(f"  {name}: {res['mean_total_seconds']:.3f}s, {res['mean_tokens_per_second']:.1f} tok/s, RSS={res['mean_peak_rss_mib']:.1f} MiB")
    
    # Save results
    output_path = Path("independent-research/FINAL-MODEL-EVALUATION/FINAL_BENCHMARK_RESULTS.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(benchmark_results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")
    print("\nBenchmark complete!")


if __name__ == "__main__":
    main()