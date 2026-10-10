from pathlib import Path
import json
import math

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, log_loss

from src.supervised_data import build_supervised_array


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEAN_CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "life_os_corpus_clean.txt"
)

clean_corpus = CLEAN_CORPUS_PATH.read_text(encoding="utf-8")

total_chars = len(clean_corpus)

train_end = int(total_chars * 0.8)
validation_end = int(total_chars * 0.9)

train_text = clean_corpus[:train_end]
test_text = clean_corpus[validation_end:]


# --------------------------------------------------
# Bigram final test evaluation
# --------------------------------------------------

vocab = set(clean_corpus)
vocab_size = len(vocab)

bigram_counts = {}

for i in range(len(train_text) - 1):
    current_char = train_text[i]
    next_char = train_text[i + 1]

    if current_char not in bigram_counts:
        bigram_counts[current_char] = {}

    bigram_counts[current_char][next_char] = (
        bigram_counts[current_char].get(next_char, 0) + 1
    )


bigram_total_nll = 0.0

for i in range(len(test_text) - 1):
    current_char = test_text[i]
    next_char = test_text[i + 1]

    next_counts = bigram_counts.get(current_char, {})

    pair_count = next_counts.get(next_char, 0)
    total_after_current = sum(next_counts.values())

    probability = (pair_count + 1) / (
        total_after_current + vocab_size
    )

    bigram_total_nll += -math.log(probability)


bigram_test_nll = bigram_total_nll / (len(test_text) - 1)
bigram_test_perplexity = math.exp(bigram_test_nll)


# --------------------------------------------------
# Final sklearn context-5 test evaluation
# --------------------------------------------------

context_length = 5

model_path = (
    PROJECT_ROOT
    / "models"
    / "sklearn"
    / f"logreg_context{context_length}.joblib"
)

model = joblib.load(model_path)

X_test, y_test = build_supervised_array(
    test_text,
    context_length,
)

y_pred = model.predict(X_test)
probabilities = model.predict_proba(X_test)

classifier = model.named_steps["classifier"]
classes = classifier.classes_

supported_mask = np.isin(y_test, classes)

sklearn_test_accuracy = accuracy_score(
    y_test,
    y_pred,
)

sklearn_test_log_loss = log_loss(
    y_test[supported_mask],
    probabilities[supported_mask],
    labels=classes,
)

sklearn_test_perplexity = math.exp(
    sklearn_test_log_loss
)

unsupported_test_targets = int(
    (~supported_mask).sum()
)


# --------------------------------------------------
# Save final results
# --------------------------------------------------

results = {
    "test_characters": len(test_text),
    "bigram": {
        "test_nll": bigram_test_nll,
        "test_perplexity": bigram_test_perplexity,
    },
    "sklearn_context5": {
        "test_examples": len(y_test),
        "accuracy_all_rows": sklearn_test_accuracy,
        "log_loss_supported_rows": sklearn_test_log_loss,
        "perplexity_supported_rows": sklearn_test_perplexity,
        "unsupported_test_targets": unsupported_test_targets,
    },
}

output_path = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "final_test_results.json"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True,
)

output_path.write_text(
    json.dumps(results, indent=2),
    encoding="utf-8",
)

print(json.dumps(results, indent=2))
print("Saved to:", output_path)