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

def train_logistic_model():
    train_text, validation_text = load_train_validation_text()

    X_train, y_train = build_supervised_array(train_text, 3)
    X_validation, y_validation = build_supervised_array(validation_text, 3)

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
        / "logreg_context3_baseline.joblib"
    )

    joblib.dump(model, model_path)

    print("Model saved to:", model_path)

    metrics_path = (
    project_root
    / "outputs"
    / "metrics"
    / "sklearn"
    / "logreg_context3_baseline.json"
)

    metrics = {
        "context_length": 3,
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

def load_saved_model():
    project_root = Path(__file__).resolve().parents[1]

    model_path = (
        project_root
        / "models"
        / "sklearn"
        / "logreg_context3_baseline.joblib"
    )

    model = joblib.load(model_path)

    X_demo = np.array([
        ["m", "a", "c"]
    ])

    prediction = model.predict(X_demo)
    probabilities = model.predict_proba(X_demo)

    print("Model loaded successfully.")
    print("Context:", X_demo[0])
    print("Predicted next character:", prediction[0])
    print("Probability shape:", probabilities.shape)


if __name__ == "__main__":
    load_saved_model()