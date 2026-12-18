import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

from lifelm_v02_week_3.transformer import LifeLMGPT

from lifelm_v02_week_3.inference.load_model import load_assets

from lifelm_v02_week_3.inference.quantization import (
    load_quantized_model
)

from lifelm_v02_week_3.inference.cpu_runtime import (
    configure_cpu_threads,
    measure_text_generation
)

from lifelm_v02_week_3.inference.engine import generate_text

from lifelm_v02_week_3.inference.prompting import (
    format_prompt,
    adapt_prompt
)

from lifelm_v02_week_3.inference.context import pack_chat_history

from lifelm_v02_week_3.inference.documents import load_documents

from lifelm_v02_week_3.inference.rag import prepare_rag_prompt

import re

from lifelm_v02_week_3.inference.candidates import (
    generate_candidates,
    extract_integer_answer,
    vote_integer_answers,
    select_best_candidate
)

import time

def load_chat_model(model_name, checkpoint_dir, tokenizer_path):

    if model_name == "fp32":
        return load_assets(
            str(checkpoint_dir / "best_model.pt"),
            str(tokenizer_path)
        )

    filename = {
        "int8_blocks": "model_int8_blocks.pt",
        "int8_head": "model_int8_blocks_head.pt"
    }[model_name]

    model = load_quantized_model(
        checkpoint_dir / filename,
        model_factory=LifeLMGPT
    )

    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    eos_id = tokenizer.token_to_id("<|endoftext|>")

    if eos_id is None:
        raise ValueError("EOS token not found")

    return model, tokenizer, model.config, eos_id

def build_integer_verifier(user_text):

    match = re.fullmatch(
        r"(?:calculate\s+)?([+-]?[0-9]{1,9})\s*([+*×-])\s*([+-]?[0-9]{1,9})\s*\??",
        user_text.strip(),
        flags=re.IGNORECASE
    )

    if match is None:
        raise ValueError(
            "Best-of-N currently supports simple integer arithmetic"
        )

    left = int(match.group(1))
    operation = match.group(2)
    right = int(match.group(3))

    if operation == "+":
        expected = left + right

    elif operation == "-":
        expected = left - right

    else:
        expected = left * right

    def verifier(answer):
        return answer == expected

    return verifier

class TerminalStreamer:

    def __init__(self, tokenizer, stop_sequences, role_stopping):

        self.tokenizer = tokenizer
        self.stop_sequences = stop_sequences
        self.role_stopping = role_stopping
        self.emitted = ""

    def emit(self, text):

        if text.startswith(self.emitted):

            new_text = text[len(self.emitted):]

            print(new_text, end="", flush=True)

            self.emitted = text

    def on_tokens(self, ids):

        text = self.tokenizer.decode(list(ids)).rstrip("\ufffd")

        if self.role_stopping:
            text = text.rstrip("\r")

        safe_end = len(text)

        for stop in self.stop_sequences:

            for size in range(
                1,
                min(len(stop) - 1, len(text)) + 1
            ):

                if text.endswith(stop[:size]):

                    safe_end = min(
                        safe_end,
                        len(text) - size
                    )

        if self.role_stopping:

            line_start = text.rfind("\n") + 1

            tail = text[line_start:].lstrip(" \t")

            markers = ("User:", "Assistant:", "Question:")

            if any(
                len(tail) <= len(marker)
                and re.fullmatch(
                    re.escape(marker[:len(tail)]),
                    tail,
                    flags=re.IGNORECASE
                )
                for marker in markers
            ):

                boundary = max(0, line_start - 1)

                if boundary > 0 and text[boundary - 1] == "\r":
                    boundary -= 1

                safe_end = min(safe_end, boundary)

        self.emit(text[:safe_end])

    def finish(self, text):

        if text.startswith(self.emitted):
            self.emit(text)

        else:
            print(f"\nFinal response: {text}", end="")

        print()

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["fp32", "int8_blocks", "int8_head"],
        default="fp32"
    )

    parser.add_argument(
        "--threads",
        type=int,
        choices=[1, 2, 4, 8, 16],
        default=None
    )


    parser.add_argument(
        "--mode",
        choices=[
            "raw", "qa", "chat", "definition",
            "worked_solution", "few_shot", "auto", "rag"
        ],
        default="raw"
    )

    parser.add_argument("--examples", type=Path, default=None)

    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--typical-p", type=float, default=1.0)

    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--repetition-window", type=int, default=64)
    parser.add_argument("--frequency-penalty", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)

    parser.add_argument(
        "--dynamic-temperature-min",
        type=float,
        default=None
    )

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--short-cycle-detection", action="store_true")
    parser.add_argument("--initial-eos-suppression", action="store_true")
    parser.add_argument("--role-stopping", action="store_true")
    parser.add_argument("--soft-stop-tokens", type=int, default=None)

    parser.add_argument("--stop", action="append", default=[])

    parser.add_argument(
        "--documents",
        nargs="+",
        type=Path,
        default=None
    )

    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--chunk-overlap", type=int, default=32)
    parser.add_argument("--rag-top-k", type=int, default=3)

    parser.add_argument(
        "--selection",
        choices=["single", "self_consistency", "best_of_n"],
        default="single"
    )

    parser.add_argument(
        "--num-candidates",
        type=int,
        choices=range(2, 17),
        default=3
    )

    parser.add_argument("--stream", action="store_true")

    args = parser.parse_args()

    generation_options = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "min_p": args.min_p,
        "eta": args.eta,
        "typical_p": args.typical_p,
        "repetition_penalty": args.repetition_penalty,
        "repetition_window": args.repetition_window,
        "frequency_penalty": args.frequency_penalty,
        "presence_penalty": args.presence_penalty,
        "dynamic_temperature_min": args.dynamic_temperature_min,
        "seed": args.seed,
        "short_cycle_detection": args.short_cycle_detection,
        "initial_eos_suppression": args.initial_eos_suppression,
        "role_stopping": args.role_stopping,
        "soft_stop_tokens": args.soft_stop_tokens,
        "stop_sequences": tuple(args.stop),
        "use_optimized": True
    }

    examples = ()

    if args.examples is not None:
        examples = json.loads(
            args.examples.read_text(encoding="utf-8")
        )

    if args.mode == "few_shot" and not examples:
        parser.error("Few-shot mode requires --examples")

    chunks = []

    if args.mode == "rag":

        if not args.documents:
            parser.error("RAG mode requires --documents")

        document_paths = []

        for path in args.documents:

            path = path.expanduser()

            if path.is_dir():

                document_paths.extend(
                    sorted(
                        file for file in path.rglob("*")
                        if file.is_file()
                        and file.suffix.lower() in (".txt", ".md")
                    )
                )

            elif path.is_file():
                document_paths.append(path)

            else:
                parser.error(f"Document path not found: {path}")

        document_paths = list(
            dict.fromkeys(
                path.resolve() for path in document_paths
            )
        )

        if not document_paths:
            parser.error("No supported documents found")

        try:
            chunks = load_documents(
                document_paths,
                chunk_size=args.chunk_size,
                overlap=args.chunk_overlap
            )

        except (ValueError, OSError) as error:
            parser.error(str(error))

        if not chunks:
            parser.error("No document chunks available")

        print(f"Loaded {len(document_paths)} documents")
        print(f"Created {len(chunks)} searchable chunks")

    default_threads = {
        "fp32": 1,
        "int8_blocks": 1,
        "int8_head": 2
    }

    num_threads = (
        args.threads
        if args.threads is not None
        else default_threads[args.model]
    )

    configure_cpu_threads(num_threads)

    checkpoint_dir = Path(
        "~/Downloads/LIFE_LM TRAINING/"
        "KAGGLE_FINAL_Training_for_real_this_Time/"
        "FINAL_KAGGLE_TRAINING_11hr"
    ).expanduser()

    tokenizer_path = Path(
        "lifelm_v02_week_3/data/bpe_16k/tokenizer.json"
    )

    print("Loading LifeLM...")

    model, tokenizer, config, eos_id = load_chat_model(
        args.model,
        checkpoint_dir,
        tokenizer_path
    )

    print("\nLifeLM v0.2")
    print(f"Model: {args.model}")
    print(f"CPU threads: {num_threads}")
    print(f"Context length: {config['context_length']}")
    print(f"Prompt mode: {args.mode}")
    print("Type /reset to clear history or /exit to quit.\n")

    history = []

    while True:

        try:
            user_text = input("You: ").strip()

        except (EOFError, KeyboardInterrupt):
            print()
            break

        if user_text == "/exit":
            break

        if user_text == "/reset":
            history.clear()
            print("History cleared.\n")
            continue

        if not user_text:
            continue

        try:

            mode = args.mode
            prompt_input = user_text
            dropped_turns = 0
            rag_result = None

            if mode == "auto":
                prompt_input, mode = adapt_prompt(user_text)

            verifier = None

            if args.selection != "single":

                if mode not in (
                    "raw", "qa", "worked_solution", "few_shot"
                ):
                    raise ValueError(
                        "Candidate selection requires an integer-answer prompt mode"
                    )

                if args.selection == "best_of_n":
                    verifier = build_integer_verifier(user_text)

                prompt_input += (
                    "\nEnd your solution with a separate line "
                    "in the format: Final answer: <integer>"
                )

            if mode == "rag":

                rag_result = prepare_rag_prompt(
                    user_text=prompt_input,
                    chunks=chunks,
                    tokenizer=tokenizer,
                    context_length=config["context_length"],
                    max_new_tokens=args.max_new_tokens,
                    top_k=args.rag_top_k
                )

                prompt = rag_result["prompt"]
                prompt_ids = tokenizer.encode(prompt).ids

            elif mode == "chat":

                prompt, prompt_ids, dropped_turns = pack_chat_history(
                    user_text=prompt_input,
                    history=history,
                    tokenizer=tokenizer,
                    context_length=config["context_length"],
                    max_new_tokens=args.max_new_tokens
                )

            else:

                if mode == "few_shot":

                    prompt = format_prompt(
                        prompt_input,
                        mode=mode,
                        examples=examples
                    )

                else:

                    prompt = format_prompt(
                        prompt_input,
                        mode=mode
                    )

                prompt_ids = tokenizer.encode(prompt).ids

            if not prompt_ids:
                raise ValueError("Empty encoded prompt")

            if (
                len(prompt_ids) + args.max_new_tokens
                > config["context_length"]
            ):
                raise ValueError("Input exceeds available context")

            streamer = None
            metrics = None

            if args.selection == "single":

                if args.stream:

                    streamer = TerminalStreamer(
                        tokenizer,
                        generation_options["stop_sequences"],
                        generation_options["role_stopping"]
                    )

                    print("LifeLM: ", end="", flush=True)

                text, ids, reason, metrics = measure_text_generation(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_ids=prompt_ids,
                    context_length=config["context_length"],
                    eos_id=eos_id,
                    on_token=(
                        streamer.on_tokens
                        if streamer is not None
                        else None
                    ),
                    **generation_options
                )

            else:

                started = time.perf_counter()

                candidates = generate_candidates(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_ids=prompt_ids,
                    context_length=config["context_length"],
                    eos_id=eos_id,
                    num_candidates=args.num_candidates,
                    **generation_options
                )

                elapsed = time.perf_counter() - started

                total_tokens = sum(
                    len(candidate["ids"])
                    for candidate in candidates
                )

                print(
                    f"Candidate generation: {elapsed:.3f}s | "
                    f"{total_tokens} total tokens"
                )

                answers = [
                    extract_integer_answer(candidate)
                    for candidate in candidates
                ]

                print(f"Candidate answers: {answers}")

                selected = None

                if args.selection == "self_consistency":

                    winner, counts = vote_integer_answers(
                        candidates
                    )

                    print(f"Votes: {counts}")

                    if winner is not None:

                        selected = next(
                            candidate for candidate in candidates
                            if extract_integer_answer(candidate) == winner
                        )

                elif args.selection == "best_of_n":

                    selected = select_best_candidate(
                        candidates,
                        verifier
                    )

                if selected is None:

                    print("LifeLM: No acceptable candidate found.\n")
                    continue

                text = selected["text"]
                ids = selected["ids"]
                reason = selected["reason"]

                print(f"Selected candidate seed: {selected['seed']}")

            if streamer is not None:

                streamer.finish(text)

            else:

                print(f"LifeLM: {text}")

            if mode == "chat":

                if dropped_turns > 0:
                    del history[:dropped_turns]

                if text.strip():
                    history.append((user_text, text.strip()))

            if metrics is not None:

                speed = metrics["tokens_per_second"]

                speed_text = (
                    f"{speed:.2f} tok/s"
                    if speed is not None
                    else "N/A"
                )

                print(
                    f"\nTokens: {metrics['generated_tokens']} | "
                    f"Time: {metrics['total_seconds']:.3f}s | "
                    f"Speed: {speed_text}"
                )

                if metrics["ttft_seconds"] is not None:

                    print(
                        f"TTFT: "
                        f"{metrics['ttft_seconds'] * 1000:.2f} ms"
                    )

            print(f"Stop reason: {reason}")

            if rag_result is not None:

                if rag_result["used"]:

                    print("\nEvidence supplied to model:")

                    for chunk in rag_result["used"]:

                        print(
                            f"- {chunk['source']} "
                            f"(chunk {chunk['chunk_index']})"
                        )

                else:

                    print("\nNo evidence supplied. Using QA fallback.")

            print()

        except KeyboardInterrupt:

            print("\nGeneration cancelled.\n")
            continue

        except ValueError as error:

            print(f"\nError: {error}\n")

    print("LifeLM closed.")

if __name__ == "__main__":
    main()
