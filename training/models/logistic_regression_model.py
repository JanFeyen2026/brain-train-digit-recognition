from __future__ import annotations

from sklearn.linear_model import LogisticRegression


def build_model():
    """
    Baseline classifier for handwritten digit recognition.
    """
    return LogisticRegression(
        max_iter=3000,
        solver="lbfgs",
        random_state=42,
    )