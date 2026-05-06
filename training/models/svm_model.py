from __future__ import annotations

from sklearn.svm import SVC


def build_model():
    return SVC(
        C=10.0,
        kernel="rbf",
        gamma="scale",
        probability=True,
        random_state=42,
        verbose=True,
    )