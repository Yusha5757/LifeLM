import numpy as np
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, log_loss
from src.supervised_data import (
    load_train_validation_text,
    build_supervised_array,
)
import json
from pathlib import Path
import joblib

import time

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt


def demo_one_hot_encoding():
    X_demo = np.array([
        ["m", "a", "c"],
        ["a", "c", "h"],
        ["c", "h", "i"],
    ])

    print("1. Demo data created")

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True,
    )

    print("2. Encoder created")
    print("3. Starting fit_transform")



    X_encoded = encoder.fit_transform(X_demo)
    print("4. fit_transform finished")

    print("Original shape:", X_demo.shape)
    print("Encoded shape:", X_encoded.shape)
    print("\nSparse representation:")
    print(X_encoded)
    print("Categories per position:", encoder.categories_)
    print("\nDense representation:")
    print(X_encoded.toarray())


def encode_real_data():
    train_text, validation_text = load_train_validation_text()

    X_train, y_train = build_supervised_array(train_text, 3)
    X_validation, y_validation = build_supervised_array(validation_text, 3)

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True,
    )

    X_train_encoded = encoder.fit_transform(X_train)
    X_validation_encoded = encoder.transform(X_validation)

    print("Original X_train shape:", X_train.shape)
    print("Encoded X_train shape:", X_train_encoded.shape)

    print("Original X_validation shape:", X_validation.shape)
    print("Encoded X_validation shape:", X_validation_encoded.shape)

    print(
        "Categories per position:",
        [len(categories) for categories in encoder.categories_]
    )

    print("Stored train values:", X_train_encoded.nnz)
    print("Stored validation values:", X_validation_encoded.nnz)

def train_logistic_model(context_length):
    train_text, validation_text = load_train_validation_text()

    X_train, y_train = build_supervised_array(
    train_text,
    context_length,
)

    X_validation, y_validation = build_supervised_array(
        validation_text,
        context_length,
    )
    model = Pipeline([
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                solver="saga",
                max_iter=50,
                tol=1e-3,
                random_state=42,
            ),
        ),
    ])

    print("Training examples:", X_train.shape)
    print("Target shape:", y_train.shape)
    print("Starting Logistic Regression training...")

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    print("Training finished.")
    print("Training time:", training_time, "seconds")

    print("Starting validation...")

    y_pred = model.predict(X_validation)
    y_proba = model.predict_proba(X_validation)

    print("Validation predictions:", y_pred.shape)
    print("Validation probabilities:", y_proba.shape)

    classifier = model.named_steps["classifier"]
    print("Number of model classes:", len(classifier.classes_))
    accuracy = accuracy_score(y_validation, y_pred)

    known_target_mask = np.isin(
        y_validation,
        classifier.classes_,
    )

    known_y_validation = y_validation[known_target_mask]
    known_y_proba = y_proba[known_target_mask]

    validation_log_loss = log_loss(
        known_y_validation,
        known_y_proba,
        labels=classifier.classes_,
    )

    unknown_target_count = np.sum(~known_target_mask)
    validation_perplexity = np.exp(validation_log_loss)

    print("Validation perplexity:", validation_perplexity)
    print("Validation accuracy:", accuracy)
    print("Validation log loss:", validation_log_loss)
    print("Unsupported validation targets:", unknown_target_count)

    project_root = Path(__file__).resolve().parents[1]

    model_path = (
        project_root
        / "models"
        / "sklearn"
        / f"logreg_context{context_length}.joblib"
    )

    joblib.dump(model, model_path)

    print("Model saved to:", model_path)

    metrics_path = (
    project_root
    / "outputs"
    / "metrics"
    / "sklearn"
    / f"logreg_context{context_length}.json"
)

    metrics = {
        "context_length": context_length,
        "train_examples": int(X_train.shape[0]),
        "validation_examples": int(X_validation.shape[0]),
        "model_classes": int(len(classifier.classes_)),
        "validation_accuracy": float(accuracy),
        "validation_log_loss": float(validation_log_loss),
        "validation_perplexity": float(validation_perplexity),
        "unsupported_validation_targets": int(unknown_target_count),
        "training_time_seconds": float(training_time),
        "log_loss_scope": "validation targets present in training classes",
    }

    metrics_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("Metrics saved to:", metrics_path)

def load_saved_model(context_length):
    project_root = Path(__file__).resolve().parents[1]

    model_path = (
        project_root
        / "models"
        / "sklearn"
        / f"logreg_context{context_length}.joblib"
    )

    model = joblib.load(model_path)

    X_demo = np.array([
    list("machine learning"[:context_length])
])
    prediction = model.predict(X_demo)
    probabilities = model.predict_proba(X_demo)

    print("Model loaded successfully.")
    print("Context:", X_demo[0])
    print("Predicted next character:", prediction[0])
    print("Probability shape:", probabilities.shape)


def generate_text(seed, context_length=5, num_chars=200, random_state=42):
    project_root = Path(__file__).resolve().parents[1]

    model_path = (
        project_root
        / "models"
        / "sklearn"
        / f"logreg_context{context_length}.joblib"
    )

    model = joblib.load(model_path)

    classifier = model.named_steps["classifier"]
    classes = classifier.classes_

    rng = np.random.default_rng(random_state)

    generated = seed

    for _ in range(num_chars):
        context = generated[-context_length:]

        X_context = np.array([
            list(context)
        ])

        probabilities = model.predict_proba(X_context)[0]

        next_char = rng.choice(
            classes,
            p=probabilities,
        )

        generated += next_char

    return generated


def save_generation_samples():
    project_root = Path(__file__).resolve().parents[1]

    output_path = (
        project_root
        / "outputs"
        / "generated_text"
        / "sklearn"
        / "context5_samples.md"
    )

    seeds = [
        "machine learning",
        "gradient descent",
        "linear regression",
        "neural network",
        "attention",
    ]

    samples = []

    for i, seed in enumerate(seeds):
     for sample_num in range(3):
        text = generate_text(
            seed=seed,
            context_length=5,
            num_chars=200,
            random_state=42 + i * 10 + sample_num,
        )

        samples.append(
            f"## Seed: {seed} — Sample {sample_num + 1}\n\n{text}\n"
        )

    output_path.write_text(
        "\n".join(samples),
        encoding="utf-8",
    )

    print("Generation samples saved to:", output_path)

def inspect_validation_errors(
    context_length=5,
    num_errors=15,
    random_state=42,
):
    project_root = Path(__file__).resolve().parents[1]

    model_path = (
        project_root
        / "models"
        / "sklearn"
        / f"logreg_context{context_length}.joblib"
    )

    model = joblib.load(model_path)

    _, validation_text = load_train_validation_text()

    X_validation, y_validation = build_supervised_array(
        validation_text,
        context_length,
    )

    y_pred = model.predict(X_validation)

    error_indices = np.flatnonzero(
        y_pred != y_validation
    )

    rng = np.random.default_rng(random_state)

    chosen_indices = rng.choice(
        error_indices,
        size=min(num_errors, len(error_indices)),
        replace=False,
    )

    for index in chosen_indices:
        context = "".join(X_validation[index])
        actual = y_validation[index]
        predicted = y_pred[index]

        print(
            repr(context),
            "-> actual:",
            repr(actual),
            "| predicted:",
            repr(predicted),
        )


def save_perplexity_plot():
    project_root = Path(__file__).resolve().parents[1]

    output_path = (
        project_root
        / "outputs"
        / "figures"
        / "sklearn"
        / "perplexity_comparison.png"
    )

    models = [
        "Unigram",
        "Bigram",
        "LogReg C3",
        "LogReg C5",
    ]

    perplexities = [
        35.6471,
        17.8046,
        14.2745,
        13.5022,
    ]

    plt.figure(figsize=(8, 5))
    plt.bar(models, perplexities)

    plt.title("LifeLM Validation Perplexity")
    plt.ylabel("Perplexity — lower is better")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    print("Plot saved to:", output_path)



        
if __name__ == "__main__":
    save_perplexity_plot()