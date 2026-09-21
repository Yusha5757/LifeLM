from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEAN_CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "life_os_corpus_clean.txt"
)

def build_supervised_examples(text, context_length=3):
    X = []
    y = []

    for i in range(len(text) - context_length):
        context = list(text[i:i + context_length])
        target = text[i + context_length]

        X.append(context)
        y.append(target)

    return X, y

def load_train_validation_text():

    clean_corpus = CLEAN_CORPUS_PATH.read_text(encoding="utf-8")

    total_chars = len(clean_corpus)

    train_end = int(total_chars * 0.8)
    validation_end = int(total_chars * 0.9)

    train_text = clean_corpus[:train_end]
    validation_text = clean_corpus[train_end:validation_end]

    return train_text, validation_text

def build_supervised_array(text, context_length=3):
    chars = np.fromiter(text, dtype="<U1")

    windows = np.lib.stride_tricks.sliding_window_view(
        chars,
        context_length + 1,
    )

    X = windows[:, :context_length]
    y = windows[:, context_length]

    return X, y

if __name__ == "__main__":
    train_text, validation_text = load_train_validation_text()

    X_train, y_train = build_supervised_array(train_text, 3)
    X_validation, y_validation = build_supervised_array(validation_text, 3)

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_validation:", X_validation.shape)
    print("y_validation:", y_validation.shape)

    print("First training example:", X_train[0], "->", y_train[0])
    print("Last training example:", X_train[-1], "->", y_train[-1])