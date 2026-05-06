from __future__ import annotations

from sklearn.neural_network import MLPClassifier


def build_model():
    """
    Neural-network classifier for handwritten digit recognition.
    """
    return MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size=128,
        learning_rate="adaptive",
        learning_rate_init=0.001,
        max_iter=50,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=8,
        random_state=42,
        verbose=True,
    )