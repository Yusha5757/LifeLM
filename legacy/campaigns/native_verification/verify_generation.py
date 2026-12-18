"""Bounded LifeLM development evaluation. No evaluation corpus is loaded."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import torch
import tokenizers

from lifelm_v02_week_3.inference.cpu_runtime import configure_cpu_threads, measure_text_generation
from lifelm_v02_week_3.inference.engine import AdaptiveRepetition
from lifelm_v02_week_3.inference.load_model import load_model, TOKENIZER_SHA256
from lifelm_v02_week_3.inference.prompting import format_prompt
from lifelm_v02_week_3.inference.stopping import detect_generation_stop, repeated_ngram_rate, repeated_sentences


HERE = Path(__file__).resolve().parent
BASE = {"repetition_penalty": 1.12}
PRESETS = {
    "native": {"repetition_penalty": 1.0},
    "previous": BASE,
    "trigram": BASE | {"no_repeat_ngram_size": 3},
    "adaptive": BASE | {"adaptive": AdaptiveRepetition()},
    "frequency": BASE | {"frequency_penalty": 0.35, "presence_penalty": 0.15},
}
ENGINE_BASE = dict(context_length=2048, temperature=0.0, top_p=1.0, top_k=None, min_p=0.0,
                   seed=42, repetition_window=64, repetition_scope="generated",
                   repetition_guard=True, repetition_threshold=3, eos_stopping=True, use_optimized=True,
                   kv_cache_enabled=True, frequency_penalty=0.0, presence_penalty=0.0,
                   no_repeat_ngram_size=0, adaptive=None, max_new_tokens=96)
EXTRA = [
    {"id": "hello", "q": "Hello!", "ref": "A greeting appropriate to the user."},
    {"id": "gradient", "q": "What is gradient descent?", "ref": "Iterative steps against the objective gradient to reduce the objective."},
    {"id": "overfit", "q": "What is overfitting?", "ref": "Fitting training-specific noise or patterns at the expense of generalization."},
    {"id": "precision", "q": "How do precision and recall differ?", "ref": "Precision divides true positives by predicted positives. Recall divides true positives by actual positives."},
    {"id": "split", "q": "Why should a test set be kept separate during hyperparameter tuning?", "ref": "Reusing test results for tuning biases the final estimate of generalization."},
    {"id": "feature", "q": "I standardized my training data. Should I fit a separate scaler on the test set?", "ref": "Fit preprocessing on the training set and reuse those fitted statistics on the test set."},
    {"id": "trees", "q": "Explain how random forests use multiple trees to make a prediction.", "ref": "Trees trained with randomness combine predictions by averaging or voting."},
    {"id": "raw", "q": "The difference between training loss and validation loss is", "style": "raw", "ref": "Training and validation loss are measured on different data."},
    {"id": "binary", "q": "In a binary classifier with 8 true positives and 2 false positives, what is precision?", "ref": "8/(8+2) = 0.8."},
]


def historical_panel():
    panel = json.loads((HERE.parent / "FINAL-MODEL-EVALUATION" / "panels.json").read_text())
    approved = {"a-calib", "a-ground", "a-dialog"}
    return [row for row in panel["a"] if row["id"] in approved] + [
        {"id": "e-threshold", "max": 80, "q": "Explain why choosing a lower classification threshold can reduce missed positives.",
         "ref": "More predictions are positive, catching more true positives and potentially increasing false positives."},
        {"id": "e-data", "max": 80, "q": "When a training set has many exact duplicate examples, why must duplicates be handled before splitting?",
         "ref": "Duplicates across partitions leak information and inflate measured generalization."},
        {"id": "e-reg", "max": 72, "q": "What does L2 regularization do in linear regression?",
         "ref": "Adds a penalty proportional to the sum of squared coefficients."},
    ]


def metrics(ids, text, reason):
    grams = list(zip(ids, ids[1:], ids[2:], ids[3:]))
    counts = Counter(grams)
    repeat4 = sum(counts[g] > 1 for g in grams) / len(grams) if grams else None
    role = detect_generation_stop(text, role_stopping=True)[1] is not None
    sentences = repeated_sentences(text)
    return dict(historical_repeat4=repeat4, repeated_occurrence4=repeated_ngram_rate(ids),
                repeated_occurrence3=repeated_ngram_rate(ids, 3), repeated_sentence_max=sentences,
                role_echo=role, short_output=len(ids) < 4, natural_eos=reason == "eos",
                degenerate=not text.strip() or role or sentences >= 2 or reason == "repetition"
                or repeat4 is not None and repeat4 >= 0.30)


def formatted(row, style):
    q = row["q"]
    if style == "definition":
        q = q.removeprefix("What is ").removesuffix("?")
    history = row.get("history", []) if style == "chat" else []
    return "".join(f"User: {u}\nAssistant: {a}\n" for u, a in history) + format_prompt(q, style)


def run_one(model, tokenizer, row, name, stage, *, style=None, options=None, precision="fp32"):
    style = style or row.get("style", "chat")
    prompt = row.get("prompt") if style == "chat" and "prompt" in row else formatted(row, style)
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    settings = ENGINE_BASE | PRESETS[name] | {"max_new_tokens": row.get("max", 96)} | (options or {})
    diagnostics = {}
    output, generated, reason, timing = measure_text_generation(
        model=model, tokenizer=tokenizer, prompt_ids=ids, vocab_size=tokenizer.get_vocab_size(),
        diagnostics=diagnostics, **settings,
    )
    settings = {k: vars(v) if isinstance(v, AdaptiveRepetition) else v for k, v in settings.items()}
    return dict(stage=stage, id=row["id"], preset=name, style=style, question=row["q"],
                reference=row.get("ref"), formatted_prompt=prompt, prompt_ids=ids,
                generated_ids=generated, text=output, stop_reason=reason, settings=settings,
                precision=precision, timing=timing, diagnostics=diagnostics,
                metrics=metrics(generated, output, reason))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["screen", "confirm"])
    parser.add_argument("--promote", nargs="+", default=["trigram", "adaptive"],
                        choices=["trigram", "adaptive", "frequency"])
    args = parser.parse_args()
    configure_cpu_threads(4, 1)
    model, tokenizer, _, _, metadata = load_model()
    panel = historical_panel()
    if args.stage == "screen":
        specs = [(row, name, "A", {}) for row in panel for name in ("native", "previous")]
        specs += [(row, name, "B", {}) for row in panel[-4:] for name in ("trigram", "adaptive", "frequency")]
        specs += [(EXTRA[1], "previous", "B-format", {"style": style}) for style in ("chat", "qa", "raw", "definition")]
    else:
        confirm = [{**row, "max": 96} for row in panel] + EXTRA
        specs = [(row, name, "C", {}) for row in confirm for name in ("native", "previous", *args.promote)]
    path = HERE / f"generation_{args.stage}.json"
    evidence = {"model": metadata.to_dict(), "tokenizer_sha256": TOKENIZER_SHA256,
                "python": sys.version, "torch": str(torch.__version__), "tokenizers": tokenizers.__version__,
                "planned_count": len(specs), "runs": []}
    for row, name, stage, kwargs in specs:
        result = run_one(model, tokenizer, row, name, stage, **kwargs)
        evidence["runs"].append(result)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        temp.replace(path)
        print(stage, row["id"], name, result["stop_reason"], result["metrics"]["historical_repeat4"], flush=True)


if __name__ == "__main__":
    main()
