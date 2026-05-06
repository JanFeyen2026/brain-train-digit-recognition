from __future__ import annotations

"""
Game-side feedback records and CSV repository.

This module is specifically for feedback captured during gameplay,
not from the standalone tester tools.

Current scope:
- single-stroke game capture only
- append-only CSV storage
- includes processed features and model-context metadata

The goal is to make game sessions a real ML data source.
"""

from dataclasses import dataclass
from pathlib import Path
import csv
from typing import Any


@dataclass
class GameStrokeFeedbackRecord:
    """
    One single-stroke gameplay feedback record.

    Attributes:
        source_type:
            Fixed source tag for this collection path.

        trained_dataset_name:
            Dataset name the current model configuration was built from
            (for example: sklearn_digits, mnist, usps).

        vocab_mode:
            The active vocabulary mode at prediction time.

        target_image_size:
            Model input size used by the current recognizer.

        expected_text:
            What the game expected for this question, as text.

        predicted_text:
            What the recognizer returned for this single stroke.

        is_correct:
            1 if the prediction matched the expected text, else 0.

        confidence:
            Confidence score if available.

        was_blank:
            1 if the captured image appeared blank, else 0.

        inference_source:
            Where the prediction came from:
            - api
            - local
            - blank

        processed_features:
            Flattened processed feature vector.
        """
    source_type: str
    trained_dataset_name: str
    vocab_mode: str
    target_image_size: int
    expected_text: str
    predicted_text: str
    is_correct: int
    confidence: float | None
    was_blank: int
    inference_source: str
    processed_features: list[float]

    def to_row(self) -> dict[str, Any]:
        """
        Convert the record into a flat CSV row.
        """
        row: dict[str, Any] = {
            "source_type": self.source_type,
            "trained_dataset_name": self.trained_dataset_name,
            "vocab_mode": self.vocab_mode,
            "target_image_size": int(self.target_image_size),
            "expected_text": self.expected_text,
            "predicted_text": self.predicted_text,
            "is_correct": int(self.is_correct),
            "confidence": (
                float(self.confidence) if self.confidence is not None else ""
            ),
            "was_blank": int(self.was_blank),
            "inference_source": self.inference_source,
        }

        for i, value in enumerate(self.processed_features):
            row[f"px_{i}"] = float(value)

        return row


class GameStrokeFeedbackRepository:
    """
    Append-only CSV repository for game-captured single-stroke feedback.
    """

    def __init__(self, csv_path: str | Path) -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: GameStrokeFeedbackRecord) -> None:
        row = record.to_row()
        file_exists = self.csv_path.exists()

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)