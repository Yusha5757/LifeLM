import torch
import time
import resource

from lifelm_v02_week_3.inference.engine import (
    generate_ids,
    generate_text
)

def configure_cpu_threads(
    num_threads,
    num_interop_threads=1
):

    if type(num_threads) is not int or num_threads < 1:
        raise ValueError("Invalid CPU thread count")

    if (
        type(num_interop_threads) is not int
        or num_interop_threads < 1
    ):
        raise ValueError("Invalid interop thread count")

    torch.set_num_threads(num_threads)

    torch.set_num_interop_threads(num_interop_threads)

    return {
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads()
    }

def _measure_generation(generation_function, **generation_options):

    timings = {}

    wall_started = time.perf_counter()
    cpu_started = time.process_time()

    result = generation_function(
        **generation_options,
        timings=timings
    )

    wall_finished = time.perf_counter()
    cpu_finished = time.process_time()

    generated_ids = result[-2]

    total_seconds = wall_finished - wall_started
    cpu_seconds = cpu_finished - cpu_started

    generated_tokens = len(generated_ids)
    first_token_at = timings["first_token_at"]

    ttft_seconds = None
    decode_seconds = None
    decode_tokens_per_second = None

    if first_token_at is not None:

        ttft_seconds = first_token_at - wall_started
        decode_seconds = wall_finished - first_token_at

        if generated_tokens > 1 and decode_seconds > 0:

            decode_tokens_per_second = (
                (generated_tokens - 1) / decode_seconds
            )

    tokens_per_second = (
        generated_tokens / total_seconds
        if total_seconds > 0
        else None
    )

    peak_rss_mib = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / 1024
    )

    metrics = {
        "generated_tokens": generated_tokens,
        "prefill_seconds": timings["prefill_seconds"],
        "ttft_seconds": ttft_seconds,
        "decode_seconds": decode_seconds,
        "total_seconds": total_seconds,
        "tokens_per_second": tokens_per_second,
        "decode_tokens_per_second": decode_tokens_per_second,
        "cpu_seconds": cpu_seconds,
        "peak_rss_mib": peak_rss_mib,
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads()
    }

    return (*result, metrics)


def measure_generation(**generation_options):

    return _measure_generation(
        generate_ids,
        **generation_options
    )


def measure_text_generation(**generation_options):

    return _measure_generation(
        generate_text,
        **generation_options
    )