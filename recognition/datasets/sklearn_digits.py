from __future__ import annotations

"""
Dataset adapter for sklearn's built-in digits dataset.

This is the simplest dataset path in the project because:
- the data is local
- the native size is already 8x8
- labels are already standard digits 0-9
"""

import numpy as np
from sklearn.datasets import load_digits

from recognition.datasets.base import DatasetBundle
from recognition.datasets.image_classification_base import BaseImageClassificationDatasetAdapter


class SklearnDigitsAdapter(BaseImageClassificationDatasetAdapter):
    """
    Adapter for sklearn's built-in handwritten digits dataset.
    """

    @property
    def name(self) -> str:
        """Stable dataset name used by training/reporting code."""
        return "sklearn_digits"

    @property
    def native_image_size(self) -> tuple[int, int]:
        """Native image size for sklearn digits."""
        return (8, 8)

    @property
    def class_labels(self) -> list[str]:
        """Digit labels for the sklearn digits dataset."""
        return [str(i) for i in range(10)]

    def load(self) -> DatasetBundle:
        """
        Load sklearn digits and return a DatasetBundle.
        """
        digits = load_digits()

        X = digits.data.astype(np.float32)
        y = digits.target.astype(int)

        return DatasetBundle(
            name=self.name,
            X=X,
            y=y,
            native_image_size=self.native_image_size,
            class_labels=self.class_labels,
        )