from __future__ import annotations

"""
Adapter for sequence-level feedback data.

This module is intentionally different from the standard single-symbol dataset
adapters in the project.

Why:
- sequence feedback is text-level, not class-index-level
- rows describe whole predicted strings rather than one symbol class
- this data is useful for future sequence evaluation/training, but it is not
  yet a standard image-classification DatasetBundle

Examples of sequence feedback:
- "42"
- "317"
- later "-12.5"
- later "3/4"
"""

from pathlib import Path

import pandas as pd

from recognition.datasets.base import DatasetBundle
from recognition.datasets.image_classification_base import BaseImageClassificationDatasetAdapter


class SequenceFeedbackAdapter(BaseImageClassificationDatasetAdapter):
    """
    Adapter for sequence-level feedback CSV files.

    Current role:
    - validate the CSV structure
    - load the sequence feedback into a DataFrame

    Future role:
    - feed a sequence trainer or sequence-evaluation pipeline once that part
      of the project is built out.
    """

    def __init__(self, csv_path: str | Path) -> None:
        self.csv_path = Path(csv_path)

    @property
    def name(self) -> str:
        """Stable adapter name used for reporting and diagnostics."""
        return "sequence_feedback"

    @property
    def native_image_size(self) -> tuple[int, int]:
        """
        Placeholder size.

        Sequence feedback does not currently store one fixed image tensor per row,
        so there is no meaningful native image size yet.
        """
        return (0, 0)

    @property
    def class_labels(self) -> list[str]:
        """
        Placeholder class-label list.

        Sequence feedback is text-level, not single-class-label data.
        """
        return []

    def load_dataframe(self) -> pd.DataFrame:
        """
        Load and validate the raw sequence-feedback CSV.

        Required columns:
        - true_text
        - predicted_text
        - segment_count
        - is_correct
        """
        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Sequence feedback file not found: {self.csv_path}"
            )

        df = pd.read_csv(self.csv_path)

        required_cols = {
            "true_text",
            "predicted_text",
            "segment_count",
            "is_correct",
        }
        missing = required_cols - set(df.columns)

        if missing:
            raise ValueError(
                "Sequence feedback CSV is missing required columns: "
                f"{sorted(missing)}"
            )

        return df

    def load(self) -> DatasetBundle:
        """
        Not implemented as a standard DatasetBundle.

        Reason:
        sequence feedback is not yet represented as a flat single-symbol
        classification dataset.

        For now, callers should use load_dataframe().

        Later, if you build a sequence-level trainer, this adapter can either:
        - expose a new sequence bundle type
        - or be consumed directly by a sequence trainer/evaluator
        """
        raise NotImplementedError(
            "Sequence feedback is not a standard single-symbol DatasetBundle. "
            "Use load_dataframe() for now. A sequence-level trainer can later "
            "consume this adapter directly."
        )