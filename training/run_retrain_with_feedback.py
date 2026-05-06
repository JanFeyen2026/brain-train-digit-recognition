from __future__ import annotations

"""
Launcher for mixed-feedback retraining runs.

This script combines:
- a primary dataset (sklearn/usps/mnist)
- custom handwritten feedback examples from CSV

Edit the config lines in main() to switch dataset/image-size settings.
"""

from pathlib import Path

from recognition.core.config import get_default_config
from recognition.datasets.mnist import MNISTDigitsAdapter
from recognition.datasets.sklearn_digits import SklearnDigitsAdapter
from recognition.datasets.usps import USPSDigitsAdapter
from training.mixed_feedback_trainer import AdapterMixedFeedbackTrainer


def build_primary_adapter(dataset_name: str):
    """
    Build the primary dataset adapter for a mixed-feedback run.
    """
    name = dataset_name.lower()

    if name == "sklearn_digits":
        return SklearnDigitsAdapter()

    if name == "usps":
        return USPSDigitsAdapter()

    if name == "mnist":
        return MNISTDigitsAdapter()

    raise ValueError(
        f"Unsupported dataset_name='{dataset_name}'. "
        "Supported values: sklearn_digits, usps, mnist"
    )


def main() -> None:
    """
    Configure and launch a mixed-feedback retraining run.
    """
    project_root = Path(__file__).resolve().parent.parent
    cfg = get_default_config(project_root)

    # ============================================================
    # MIXED FEEDBACK RETRAIN CONFIG
    # ============================================================
    # Important:
    # Feedback must match the configured target image size.
    #
    # Example:
    #   target_image_size = 8  -> feedback must be 64 features
    #   target_image_size = 28 -> feedback must be 784 features
    # ============================================================

    cfg.dataset_name = "sklearn_digits"
    cfg.target_image_size = 8
    cfg.vocab_mode = "basic"

    # Model options:
    # - logistic_regression
    # - mlp
    # - random_forest
    # - extra_trees
    # - svm
    cfg.model_type = "logistic_regression"

    # Keep augmentation off for feedback retrain until feedback data is audited.
    cfg.augmentation.enabled = False

    cfg.experiment_name = (
        f"mixed_feedback_{cfg.dataset_name}_"
        f"{cfg.target_image_size}x{cfg.target_image_size}_"
        f"{cfg.vocab_mode}_{cfg.model_type}"
    )

    print("=" * 100)
    print("STARTING MIXED FEEDBACK RETRAIN")
    print("=" * 100)
    print(f"Dataset              : {cfg.dataset_name}")
    print(f"Target image size    : {cfg.target_image_size}x{cfg.target_image_size}")
    print(f"Expected features    : {cfg.target_image_size ** 2}")
    print(f"Vocabulary mode      : {cfg.vocab_mode}")
    print(f"Class labels         : {cfg.class_labels}")
    print(f"Model type           : {cfg.model_type}")
    print(f"Feedback CSV         : {cfg.custom_feedback_path}")
    print(f"Experiment name      : {cfg.experiment_name}")
    print("=" * 100)

    primary_adapter = build_primary_adapter(cfg.dataset_name)

    trainer = AdapterMixedFeedbackTrainer(
        config=cfg,
        primary_adapter=primary_adapter,
        feedback_csv=cfg.custom_feedback_path,
    )

    trainer.train()


if __name__ == "__main__":
    main()