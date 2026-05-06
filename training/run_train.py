from __future__ import annotations

"""
Launcher for baseline training runs.

This script is intentionally small:
- build training config
- choose dataset/trainer
- choose model type
- run training
"""

from pathlib import Path

from training.config import get_default_training_config
from training.mnist_trainer import MNISTTrainer
from training.sklearn_trainer import SklearnTrainer
from training.usps_trainer import USPSTrainer


def build_trainer(cfg):
    """
    Build the appropriate baseline trainer for the configured dataset.
    """
    name = cfg.dataset_name.lower()

    if name == "sklearn_digits":
        return SklearnTrainer(cfg)

    if name == "usps":
        return USPSTrainer(cfg)

    if name == "mnist":
        return MNISTTrainer(cfg)

    raise ValueError(
        f"Unsupported dataset_name='{cfg.dataset_name}'. "
        "Supported values: sklearn_digits, usps, mnist"
    )


def main() -> None:
    """
    Configure and launch a baseline training run.
    """
    project_root = Path(__file__).resolve().parent.parent
    cfg = get_default_training_config(project_root)

    # -----------------------------
    # DATASET / IMAGE CONFIG
    # -----------------------------
    cfg.dataset_name = "mnist"
    cfg.target_image_size = 28
    cfg.vocab_mode = "basic"

    # -----------------------------
    # MODEL CONFIG
    # Options:
    # - logistic_regression
    # - mlp
    # - random_forest
    # - extra_trees
    # - svm
    # -----------------------------
    cfg.model_type = "mlp"

    # -----------------------------
    # AUGMENTATION CONFIG
    # -----------------------------
    cfg.augmentation.enabled = False

    # -----------------------------
    # REPORTING NAME
    # -----------------------------
    cfg.experiment_name = (
        f"{cfg.dataset_name}_{cfg.target_image_size}x{cfg.target_image_size}_"
        f"{cfg.vocab_mode}_{cfg.model_type}"
    )

    trainer = build_trainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()