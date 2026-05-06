from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from recognition.core.config import ModelConfig


@dataclass
class TrainingConfig(ModelConfig):
    """
    Training-specific config.

    Keeps core ModelConfig clean while allowing training runs to choose:
    - model_type
    - experiment_name
    - future training-only settings
    """

    model_type: str = "logistic_regression"
    experiment_name: str = "baseline"


def get_default_training_config(project_root: str | Path) -> TrainingConfig:
    """
    Create a default training config and ensure project dirs exist.
    """
    cfg = TrainingConfig(project_root=Path(project_root))
    cfg.ensure_dirs()
    return cfg