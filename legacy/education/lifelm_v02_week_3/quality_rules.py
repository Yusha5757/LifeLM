
def quality_flag(category, text):
    lower = text.lower()

    if "\\documentclass" in lower or "\\usepackage" in lower:
        return "broken_latex"

    if category == "ml":
        terms = (
            "machine learning",
            "neural network",
            "deep learning",
            "feature selection",
            "reinforcement learning",
            "language model",
            "transformer",
            "gradient descent",
        )

        if not any(term in lower for term in terms):
            return "review_ml"

    return "keep_candidate"
