import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

from lifelm_v02_week_3.transformer import LifeLMGPT

from lifelm_v02_week_3.inference.cpu_runtime import (
    configure_cpu_threads,
    measure_generation
)

from lifelm_v02_week_3.inference.load_model import load_assets

from lifelm_v02_week_3.inference.quantization import (
    load_quantized_model
)

from lifelm_v02_week_3.inference.engine import generate_ids


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["fp32", "int8_blocks", "int8_head"],
        required=True
    )

    parser.add_argument(
        "--threads",
        type=int,
        choices=[1, 2, 4, 8, 16],
        required=True
    )

    args = parser.parse_args()

    configure_cpu_threads(args.threads)

    checkpoint_dir = Path(
        "~/Downloads/LIFE_LM TRAINING/"
        "KAGGLE_FINAL_Training_for_real_this_Time/"
        "FINAL_KAGGLE_TRAINING_11hr"
    ).expanduser()

    tokenizer_path = Path(
        "lifelm_v02_week_3/data/bpe_16k/tokenizer.json"
    )

    if args.model == "fp32":

        model, tokenizer, config, eos_id = load_assets(
            str(checkpoint_dir / "best_model.pt"),
            str(tokenizer_path)
        )

    else:

        filename = {
            "int8_blocks": "model_int8_blocks.pt",
            "int8_head": "model_int8_blocks_head.pt"
        }[args.model]

        model = load_quantized_model(
            checkpoint_dir / filename,
            model_factory=LifeLMGPT
        )

        tokenizer = Tokenizer.from_file(
            str(tokenizer_path)
        )

        config = model.config

        eos_id = tokenizer.token_to_id("<|endoftext|>")

        if eos_id is None:
            raise ValueError("EOS token not found")

    prompt = "Machine learning is"

    prompt_ids = tokenizer.encode(prompt).ids

    generation_options = {
        "model": model,
        "prompt_ids": prompt_ids,
        "context_length": config["context_length"],
        "eos_id": eos_id,
        "temperature": 0,
        "seed": 42,
        "use_optimized": True
    }

    generate_ids(
        **generation_options,
        max_new_tokens=8
    )

    ids, reason, metrics = measure_generation(
        **generation_options,
        max_new_tokens=30
    )

    result = {
        "model": args.model,
        "prompt": prompt,
        "prompt_tokens": len(prompt_ids),
        "generated_ids": ids,
        "stop_reason": reason,
        **metrics,
        "generated_text": prompt + tokenizer.decode(ids),
    }

    print(json.dumps(result))


if __name__ == "__main__":
    main()