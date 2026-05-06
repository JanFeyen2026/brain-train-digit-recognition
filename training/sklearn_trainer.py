from __future__ import annotations

"""
Trainer for sklearn digits runs.

This trainer is the simplest baseline path because sklearn digits already
matches the common 8x8 setup used by the project.
"""

from recognition.core.config import ModelConfig
from recognition.datasets.base import DatasetBundle
from recognition.datasets.sklearn_digits import SklearnDigitsAdapter
from training.base_trainer import BaseTrainer


class SklearnTrainer(BaseTrainer):
    """
    Baseline trainer for sklearn's built-in digits dataset.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.adapter = SklearnDigitsAdapter()

    @property
    def trainer_name(self) -> str:
        """Human-readable trainer name."""
        return "sklearn_trainer"

    def load_training_bundle(self) -> DatasetBundle:
        """
        Load the sklearn digits bundle.

        This trainer expects the dataset's native size to match the configured
        target image size exactly.
        """
        bundle = self.adapter.load()

        if bundle.native_image_size != (
            self.config.target_image_size,
            self.config.target_image_size,
        ):
            raise ValueError(
                f"{bundle.name} native size {bundle.native_image_size} does not match "
                f"configured target size "
                f"{(self.config.target_image_size, self.config.target_image_size)}."
            )

        return bundle