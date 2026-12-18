"""Deterministic curation rules for preparing public conversational SFT data.

All rules are intentionally conservative and auditable.  Each rejected record
is counted under a reason tag so the audit report can show exactly how much
data each filter removed.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

MAX_CODE_LINE_FRACTION = 0.30
MAX_MATH_MARKERS = 2
MAX_ANSWER_TOKENS = 140
MIN_ANSWER_TOKENS = 2
MIN_GROUNDED_ANSWER_TOKENS = 1

_BOILERPLATE_PREFIXES = [
    r"^sure[,!.]?\s+(here('s| is)|i can|let me)\b[^.!?\n]*[.!?:]\s*",
    r"^certainly[,!.]?\s+(here('s| is)|i can|let me)\b[^.!?\n]*[.!?:]\s*",
    r"^of course[,!.]?\s+(here('s| is)|i can|let me)\b[^.!?\n]*[.!?:]\s*",
    r"^absolutely[,!.]?\s+(here('s| is)|i can|let me)\b[^.!?\n]*[.!?:]\s*",
    r"^here('s| is) (a|an|the) [^.!?\n]{0,60}[.!?:]\s*",
    r"^as an ai (language )?model[^.!?\n]*[.!?:]\s*",
    r"^i('m| am) (happy|glad) to help[^.!?\n]*[.!?:]\s*",
]
_BOILERPLATE = [re.compile(p, re.I) for p in _BOILERPLATE_PREFIXES]

_REFUSAL = re.compile(
    r"\b(i (cannot|can't|won't|will not|am unable|am not able)|"
    r"as an ai (language )?model,? i (cannot|can't)|"
    r"i('m| am) sorry,? but i (cannot|can't))\b", re.I)
_URL = re.compile(r"https?://|www\.", re.I)
_HTML = re.compile(r"</?[a-z][^>]{0,40}>", re.I)
_CODE_FENCE = re.compile(r"```")
_CODE_LINE = re.compile(
    r"^\s*(def |class |import |from \w+ import |#include|public |private |"
    r"function |var |let |const |for \(|while \(|if \(|return |</?[a-z]+>|\{|\})")
_LATEX = re.compile(r"\\(frac|begin|end|sum|int|alpha|beta|gamma|theta|mathbb|mathrm|left|right)\b|\$\$?")
_MATH_SYMBOLS = re.compile(r"[=<>^_]{2,}|\b\d+\s*[\+\-\*/]\s*\d+")
_REPEAT = re.compile(r"\b(\w+(?:\s+\w+){2,6})\b(?:\s+\1\b)+", re.I)
_ROLE_ECHO = re.compile(r"(^|\n)\s*(user|assistant|system|question|answer)\s*:", re.I)
_QUESTION_START = re.compile(r"^(what|why|how|when|where|who|which|can|could|would|should|do|does|did|is|are|will)\b", re.I)

ML_KEYWORDS = [
    "machine learning", "deep learning", "neural network", "neural net", "model",
    "training data", "training set", "test set", "validation", "overfit",
    "underfit", "regularization", "gradient", "backpropagation", "backprop",
    "loss function", "cost function", "optimizer", "learning rate", "epoch",
    "batch size", "feature", "label", "supervised", "unsupervised",
    "reinforcement", "classification", "regression", "clustering",
    "decision tree", "random forest", "svm", "support vector", "knn",
    "k-nearest", "naive bayes", "logistic regression", "linear regression",
    "precision", "recall", "f1", "confusion matrix", "roc", "auc",
    "cross-validation", "cross validation", "bias", "variance",
    "principal component", "pca", "embedding", "transformer", "attention",
    "cnn", "convolutional", "rnn", "recurrent", "lstm", "gan",
    "generative adversarial", "autoencoder", "nlp", "natural language",
    "computer vision", "reinforcement learning", "dataset", "data cleaning",
    "data preprocessing", "feature engineering", "ensemble", "boosting",
    "bagging", "xgboost", "dropout", "normalization", "standardization",
    "activation function", "relu", "sigmoid", "softmax", "perceptron",
    "hyperparameter", "grid search", "random search", "bayesian optimization",
    "k-means", "dbscan", "hierarchical clustering", "anomaly detection",
    "dimensionality reduction", "time series", "recommender", "collaborative filtering",
    "language model", "tokenization", "word embedding", "fine-tuning",
    "transfer learning", "data augmentation", "imbalanced", "class imbalance",
    "one-hot", "entropy", "information gain", "gini", "maximum likelihood",
    "linear algebra", "probability", "statistics", "hypothesis test", "p-value",
]

ML_TOPICS = {
    "linear_regression": ["linear regression", "least squares"],
    "logistic_regression": ["logistic regression"],
    "decision_tree": ["decision tree"],
    "random_forest": ["random forest"],
    "svm": ["support vector", "svm"],
    "knn": ["k-nearest", "knn"],
    "naive_bayes": ["naive bayes"],
    "clustering": ["clustering", "k-means", "dbscan"],
    "neural_network": ["neural network", "perceptron", "activation function"],
    "deep_learning": ["deep learning"],
    "cnn": ["cnn", "convolutional"],
    "rnn": ["rnn", "recurrent", "lstm"],
    "transformer": ["transformer", "attention", "embedding"],
    "generative": ["gan", "generative adversarial", "autoencoder", "vae"],
    "nlp": ["nlp", "natural language", "tokenization", "language model"],
    "vision": ["computer vision", "image classification"],
    "rl": ["reinforcement learning", "reward", "policy gradient"],
    "regularization": ["regularization", "dropout", "weight decay", "l1", "l2"],
    "optimization": ["optimizer", "gradient descent", "learning rate", "adam", "sgd"],
    "evaluation": ["precision", "recall", "f1", "roc", "auc", "confusion matrix", "accuracy"],
    "validation": ["cross-validation", "cross validation", "train test", "overfit", "underfit"],
    "features": ["feature engineering", "feature selection", "one-hot", "standardization", "normalization"],
    "data_quality": ["missing data", "imbalanced", "outlier", "data cleaning", "preprocessing"],
    "ensembles": ["ensemble", "boosting", "bagging", "xgboost"],
    "hyperparameters": ["hyperparameter", "grid search", "random search"],
    "statistics": ["probability", "statistics", "hypothesis", "p-value", "maximum likelihood"],
    "time_series": ["time series", "forecasting", "arima"],
    "recommender": ["recommender", "collaborative filtering"],
    "anomaly": ["anomaly detection"],
    "dim_reduction": ["dimensionality reduction", "pca", "principal component"],
    "efficiency": ["overfitting", "bias variance", "generalization"],
}

SEMANTIC_CUES = re.compile(
    r"\b(if|unless|suppose|imagine|therefore|thus|hence|because|since|"
    r"infer|inference|implies?|conclude|conclusion|which (one|is|would|should)|"
    r"what (would|should|happens|happened)|why (would|should|does|did)|"
    r"difference between|rather than|instead of|the same as|opposite of|"
    r"is it (possible|true|correct)|does it follow)\b", re.I)

_CONTEXT_MARKER = re.compile(r"\b(context|passage|article|story)\s*:", re.I)

_NON_ASCII_OK = set("’‘“”–—…éèêëáàâäíìîïóòôöúùûüñçÉÈÊËÁÀÂÄÍÌÎÏÓÒÔÖÚÙÛÜÑÇ")


def norm_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\s+", " ", text).strip().lower()


def digest16(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()


def dedup_pair_key(prompt: str, answer: str) -> str:
    return digest16(norm_text(prompt) + "\x1f" + norm_text(answer))


def opening_key(answer_tokens: list[int]) -> str:
    return "-".join(str(t) for t in answer_tokens[:4])


def normalize_opening(answer: str) -> tuple[str, str]:
    """Strip one safe boilerplate opener; return (new_answer, reason)."""
    text = answer.strip()
    for pattern in _BOILERPLATE:
        match = pattern.match(text)
        if match:
            remainder = text[match.end():].strip()
            if len(remainder) >= 12:
                if remainder[0].islower():
                    remainder = remainder[0].upper() + remainder[1:]
                return remainder, "stripped_opener"
    return text, "kept"


def ascii_ratio(text: str) -> float:
    visible = [c for c in text if not c.isspace()]
    if not visible:
        return 0.0
    ok = sum(1 for c in visible if ord(c) < 128 or c in _NON_ASCII_OK)
    return ok / len(visible)


def code_line_fraction(text: str) -> float:
    lines = [line for line in text.split("\n") if line.strip()]
    if not lines:
        return 0.0
    code = sum(1 for line in lines if _CODE_LINE.match(line))
    return code / len(lines)


def reject_answer(answer: str, answer_tokens: int, grounded: bool = False) -> str | None:
    low = answer.lower()
    if answer_tokens < (MIN_GROUNDED_ANSWER_TOKENS if grounded else MIN_ANSWER_TOKENS):
        return "too_short"
    if answer_tokens > MAX_ANSWER_TOKENS:
        return "too_long"
    if not grounded and len(answer.split()) < 2:
        return "single_word_non_grounded"
    if _CODE_FENCE.search(answer) or code_line_fraction(answer) > MAX_CODE_LINE_FRACTION:
        return "excessive_code"
    if len(_LATEX.findall(answer)) > MAX_MATH_MARKERS:
        return "math_dump"
    if _URL.search(answer) or _HTML.search(answer):
        return "url_or_html"
    if _ROLE_ECHO.search(answer):
        return "role_marker_echo"
    if _REPEAT.search(answer):
        return "repetitive"
    if ascii_ratio(answer) < 0.93:
        return "non_english"
    if _REFUSAL.search(answer) and answer_tokens < 40:
        return "refusal"
    if answer.strip().endswith("?") and _QUESTION_START.match(answer.strip()):
        return "assistant_question"
    # Sentence-less keyword lists and special-token soup are not conversational.
    if not re.search(r"[.!?\"]$", answer.strip()) and len(answer.split()) > 18:
        return "unterminated_answer"
    if low.count("<|endoftext|>") or "�" in answer:
        return "corrupt"
    return None


def classify_capability(source: str, user_text: str, answer_text: str,
                        multi_turn: bool, category: str | None = None) -> str:
    if source in ("stanfordnlp/coqa", "rajpurkar/squad"):
        return "contextual_comprehension"
    if _CONTEXT_MARKER.search(user_text):
        return "contextual_comprehension"
    if source == "win-wang/Machine_Learning_QA_Collection":
        return "ml_explanation"
    if source == "databricks/databricks-dolly-15k":
        if category in ("classification", "closed_qa", "information_extraction"):
            return "semantic_inference"
        if category in ("open_qa", "general_qa"):
            return "everyday_knowledge"
        return "everyday_knowledge"
    low = user_text.lower()
    if any(key in low for key in ML_KEYWORDS):
        return "ml_explanation"
    words = len(answer_text.split())
    if SEMANTIC_CUES.search(user_text) and words >= 8:
        return "semantic_inference"
    if multi_turn:
        return "conversational"
    if source in ("HuggingFaceTB/everyday-conversations-llama3.1-2k",
                  "OpenAssistant/oasst1", "allenai/soda") and words <= 35:
        return "conversational"
    return "everyday_knowledge"


def ml_concept(user_text: str) -> str:
    low = user_text.lower()
    for concept, keys in ML_TOPICS.items():
        if any(key in low for key in keys):
            return concept
    tokens = [t for t in re.findall(r"[a-z]{4,}", low) if t not in
              {"what", "which", "should", "would", "could", "there", "their",
               "about", "using", "used", "does", "have", "with", "from", "that",
               "this", "these", "those", "explain", "difference", "between",
               "machine", "learning", "model", "models", "data"}]
    return "concept:" + "-".join(tokens[:3]) if tokens else "concept:misc"


def is_english(text: str) -> bool:
    return ascii_ratio(text) >= 0.93


def is_boilerplate_only(text: str) -> bool:
    stripped = text.strip().lower()
    return stripped in {"", "hello", "hi", "hey", "thanks", "thank you", "ok", "okay"}
