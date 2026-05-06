from __future__ import annotations

"""
Dataset adapter for MNIST handwritten digits.

This adapter is intentionally responsible only for:
- loading MNIST
- converting the raw data into a DatasetBundle
- exposing native dataset metadata

It does NOT resize images to the model target size.
That should happen later in the training/preprocessing pipeline.
"""

from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml

from recognition.datasets.base import DatasetBundle
from recognition.datasets.image_classification_base import BaseImageClassificationDatasetAdapter


class MNISTDigitsAdapter(BaseImageClassificationDatasetAdapter):
    """
    MNIST handwritten digits adapter.

    Native format:
    - grayscale
    - 28x28
    - labels 0-9
    """

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

    @property
    def name(self) -> str:
        """Stable dataset name used by training/reporting code."""
        return "mnist"

    @property
    def native_image_size(self) -> tuple[int, int]:
        """MNIST native image size."""
        return (28, 28)

    @property
    def class_labels(self) -> list[str]:
        """Digit labels for MNIST."""
        return [str(i) for i in range(10)]

    def load(self) -> DatasetBundle:
        """
        Load MNIST from OpenML and return it as a DatasetBundle.

        Notes:
        - Internet is required the first time unless cached locally.
        - Returned X remains flattened in native 28x28 feature space.
        """
        data_home = str(self.cache_dir) if self.cache_dir is not None else None

        mnist = fetch_openml(
            "mnist_784",
            version=1,
            as_frame=False,
            parser="auto",
            data_home=data_home,
        )

        X = mnist.data.astype(np.float32)
        y_raw = mnist.target

        # OpenML often returns labels as strings.
        y = np.array([int(v) for v in y_raw], dtype=int)

        return DatasetBundle(
            name=self.name,
            X=X,
            y=y,
            native_image_size=self.native_image_size,
            class_labels=self.class_labels,
        )