from __future__ import annotations

"""
Trainer for MNIST-based runs.

This trainer:
- loads MNIST through its dataset adapter
- resizes features when the configured target size differs from 28x28
- delegates the shared training workflow to BaseTrainer
"""

from recognition.core.config import ModelConfig
from recognition.core.feature_resizer import FeatureResizer
from recognition.datasets.base import DatasetBundle
from recognition.datasets.mnist import MNISTDigitsAdapter
from training.base_trainer import BaseTrainer


class MNISTTrainer(BaseTrainer):
    """
    Baseline trainer for MNIST handwritten digits.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.adapter = MNISTDigitsAdapter()
        self.resizer = FeatureResizer()

    @property
    def trainer_name(self) -> str:
        """Human-readable trainer name."""
        return "mnist_trainer"

    def load_training_bundle(self) -> DatasetBundle:
        """Load the MNIST dataset bundle."""
        return self.adapter.load()

    def prepare_features(self, bundle: DatasetBundle):
        """
        Prepare MNIST features for training.

        If the configured target image size differs from MNIST's native 28x28,
        resize the flattened feature matrix before training.
        """
        target_size = (self.config.target_image_size, self.config.target_image_size)

        if bundle.native_image_size == target_size:
            return bundle.X, bundle.y

        resize_result = self.resizer.resize_flattened_dataset(
            X=bundle.X,
            source_size=bundle.native_image_size,
            target_size=target_size,
            warn_on_shrink=True,
        )

        return resize_result.X_resized, bundle.y

    def make_report(
        self,
        bundle: DatasetBundle,
        X_train,
        X_val,
        val_acc,
        status,
        archive_result,
    ):
        """
        Build the training report and add MNIST-specific resize notes when needed.
        """
        report = super().make_report(
            bundle=bundle,
            X_train=X_train,
            X_val=X_val,
            val_acc=val_acc,
            status=status,
            archive_result=archive_result,
        )

        if bundle.native_image_size != (
            self.config.target_image_size,
            self.config.target_image_size,
        ):
            report.add_note(
                f"MNIST data was resized from {bundle.native_image_size} "
                f"to {(self.config.target_image_size, self.config.target_image_size)}."
            )
            report.add_note("Information loss may occur during downsizing.")

        return report