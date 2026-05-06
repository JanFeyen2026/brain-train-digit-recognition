from __future__ import annotations

from sklearn.ensemble import ExtraTreesClassifier


def build_model():
    return ExtraTreesClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=False,
        n_jobs=-1,
        random_state=42,
        verbose=1,
    )