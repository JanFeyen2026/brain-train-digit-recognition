from __future__ import annotations

"""
Base adapter layer for image-classification datasets.

This class is slightly more specific than BaseDatasetAdapter:
it exists for datasets whose samples are image-based classification examples,
such as:
- digits
- punctuation like "."
- minus sign "-"
- fraction slash "/"

It still remains abstract and lightweight.
"""

from abc import abstractmethod

from recognition.datasets.base import BaseDatasetAdapter, DatasetBundle


class BaseImageClassificationDatasetAdapter(BaseDatasetAdapter):
    """
    Shared abstract base class for image-classification dataset adapters.

    Concrete subclasses should still implement:
    - name
    - native_image_size
    - class_labels
    - load()
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable dataset name used by training/reporting code."""
        raise NotImplementedError

    @property
    @abstractmethod
    def native_image_size(self) -> tuple[int, int]:
        """Return the native image size for the dataset."""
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