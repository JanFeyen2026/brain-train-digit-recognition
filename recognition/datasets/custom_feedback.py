from __future__ import annotations

"""
Dataset adapter for user-provided handwritten feedback examples.

This adapter loads a CSV of saved feedback samples and converts it into a
DatasetBundle compatible with the training pipeline.

Expected CSV structure:
- one `true_label` column
- pixel columns named `px_0`, `px_1`, ..., etc.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from recognition.core.config import get_default_config
from recognition.datasets.base import DatasetBundle
from recognition.datasets.image_classification_base import BaseImageClassificationDatasetAdapter


class CustomFeedbackAdapter(BaseImageClassificationDatasetAdapter):
    """
    Adapter for single-symbol handwritten feedback stored in CSV format.
    """

    def __init__(self, csv_path: str | Path, target_image_size: int = 8) -> None:
        self.csv_path = Path(csv_path)
        self._target_image_size = target_image_size

        # Infer the project root from the feedback CSV location so we can
        # reuse the shared config and vocabulary settings.
        project_root = self.csv_path.resolve().parent.parent
        self.cfg = get_default_config(project_root)

    @property
    def name(self) -> str:
        """Stable dataset name used by the training/reporting pipeline."""
        return "custom_feedback"

    @property
    def native_image_size(self) -> tuple[int, int]:
        """Native image size represented by the feedback pixel columns."""
        return (self._target_image_size, self._target_image_size)

    @property
    def class_labels(self) -> list[str]:
        """Return the active class labels from the shared config."""
        return self.cfg.class_labels

    def load(self) -> DatasetBundle:
        """
        Load the feedback CSV into a DatasetBundle.
        """
        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Custom feedback file missing: {self.csv_path}"
            )

        df = pd.read_csv(self.csv_path)

        if "true_label" not in df.columns:
            raise ValueError("CSV must contain a true_label column.")

        pixel_cols = [c for c in df.columns if c.startswith("px_")]
        expected_features = self._target_image_size * self._target_image_size

        if len(pixel_cols) != expected_features:
            raise ValueError(
                f"Expected {expected_features} pixel columns for "
                f"{self._target_image_size}x{self._target_image_size} images, "
                f"found {len(pixel_cols)}."
            )

        X = df[pixel_cols].values.astype(np.float32)

        label_to_idx = {
            str(label): idx for idx, label in enumerate(self.class_labels)
        }

        y_indices: list[int] = []
        for value in df["true_label"]:
            label_text = str(value).strip()

            if label_text not in label_to_idx:
                raise ValueError(
                    "Found unknown label "
                    f"{label_text} in feedback CSV that is missing from config."
                )

            y_indices.append(label_to_idx[label_text])

        y = np.array(y_indices, dtype=int)

        return DatasetBundle(
            name=self.name,
            X=X,
            y=y,
            native_image_size=self.native_image_size,
            class_labels=self.class_labels,
        )