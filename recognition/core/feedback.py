from __future__ import annotations

"""
Feedback record types and CSV repositories.

This module supports two broad feedback categories:

1. Classification feedback
   - single-symbol examples
   - used directly for retraining a classifier

2. Sequence feedback
   - multi-symbol answer strings
   - useful for future sequence-level evaluation and tooling

The repositories here are intentionally simple append-only CSV writers.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import csv
from typing import Any


# -----------------------------
# FEEDBACK RECORD TYPES
# -----------------------------
@dataclass
class ClassificationFeedbackRecord:
    """
    Single-symbol classification feedback.

    Examples now:
    - "7"
    - later "."
    - later "-"
    - later "/"

    `processed_features` should usually be the flattened model input
    (for example 64 values for 8x8, 256 for 16x16, etc.).
    """
    true_label: str
    predicted_label: str
    processed_features: list[float]
    source_type: str = "single_symbol"

    def to_row(self) -> dict[str, Any]:
        """
        Convert the feedback record into a flat CSV row.
        """
        row = {
            "source_type": self.source_type,
            "true_label": self.true_label,
            "predicted_label": self.predicted_label,
            "is_correct": int(self.true_label == self.predicted_label),
        }

        for i, value in enumerate(self.processed_features):
            row[f"px_{i}"] = float(value)

        return row


@dataclass
class SequenceFeedbackRecord:
    """
    Multi-digit / multi-symbol sequence feedback.

    Examples:
    - "42"
    - "317"
    - later "-12.5"
    - later "3/4"

    This is sequence-level feedback, not direct single-symbol retraining data.
    """
    true_text: str
    predicted_text: str
    segment_count: int
    source_type: str = "sequence"

    def to_row(self) -> dict[str, Any]:
        """
        Convert the sequence record into a flat CSV row.
        """
        return {
            "source_type": self.source_type,
            "true_text": self.true_text,
            "predicted_text": self.predicted_text,
            "segment_count": int(self.segment_count),
            "is_correct": int(self.true_text == self.predicted_text),
        }


# -----------------------------
# BASE REPOSITORY
# -----------------------------
class BaseFeedbackRepository(ABC):
    """
    Base class for append-only feedback repositories.
    """

    def __init__(self, csv_path: str | Path):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def append(self, record) -> None:
        """Append one record to the backing CSV file."""
        raise NotImplementedError


# -----------------------------
# CLASSIFICATION FEEDBACK REPO
# -----------------------------
class ClassificationFeedbackRepository(BaseFeedbackRepository):
    """
    CSV repository for single-symbol classification feedback.
    """

    def append(self, record: ClassificationFeedbackRecord) -> None:
        row = record.to_row()
        file_exists = self.csv_path.exists()

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)


# -----------------------------
# SEQUENCE FEEDBACK REPO
# -----------------------------
class SequenceFeedbackRepository(BaseFeedbackRepository):
    """
    CSV repository for sequence-level feedback.
    """

    def append(self, record: SequenceFeedbackRecord) -> None:
        row = record.to_row()
        file_exists = self.csv_path.exists()

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)