from __future__ import annotations

"""
Base dataset abstractions for the ML pipeline.

This module defines:
- DatasetBundle: the standard container used by training code
- BaseDatasetAdapter: the abstract interface all dataset loaders should follow

The goal is to keep dataset loading modular so trainers can work with
a shared bundle structure regardless of where the data came from.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class DatasetBundle:
    """
    Standard container for a loaded dataset.

    Attributes:
        name:
            Human-readable dataset name.

        X:
            Feature matrix with shape (n_samples, n_features).

        y:
            Integer label vector with shape (n_samples,).

        native_image_size:
            Original image size represented by the flattened features.

        class_labels:
            Human-readable labels corresponding to class indices.
    """
    name: str
    X: np.ndarray
    y: np.ndarray
    native_image_size: tuple[int, int]
    class_labels: list[str]

    @property
    def n_samples(self) -> int:
        """Return the number of samples in the dataset."""
        return int(len(self.y))

    @property
    def n_features(self) -> int:
        """
        Return the number of features per sample.

        Raises:
            ValueError if X is not a 2D feature matrix.
        """
        if self.X.ndim != 2:
            raise ValueError("X must be 2D: (n_samples, n_features)")
        return int(self.X.shape[1])


class BaseDatasetAdapter(ABC):
    """
    Abstract base class for all dataset adapters.

    Any concrete dataset adapter should provide:
    - a stable dataset name
    - its native image size
    - its class labels
    - a load() method returning a DatasetBundle
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable dataset name used by trainers and reports."""
        raise NotImplementedError

    @property
    @abstractmethod
    def native_image_size(self) -> tuple[int, int]:
        """Return the dataset's native image size."""
        raise NotImplementedError

    @property
    @abstractmethod
    def class_labels(self) -> list[str]:
        """Return the human-readable class labels for the dataset."""
        raise NotImplementedError

    @abstractmethod
    def load(self) -> DatasetBundle:
        """Load the dataset and return it as a DatasetBundle."""
        raise NotImplementedError