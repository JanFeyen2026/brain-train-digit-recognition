from __future__ import annotations

"""
Adapter for game-captured single-stroke feedback CSV data.

Current role:
- load and validate the raw CSV
- provide a DataFrame view
- optionally expose a DatasetBundle for future training experiments

For now, this is mainly a clean landing place for game-derived ML data.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from recognition.datasets.base import DatasetBundle
from recognition.datasets.image_classification_base import BaseImageClassificationDatasetAdapter


class GameFeedbackAdapter(BaseImageClassificationDatasetAdapter):
    """
    Adapter for game-captured single-stroke feedback.

    This expects rows produced by core/game_feedback.py.
    """

    def __init__(
        self,
        csv_path: str | Path,
        target_image_size: int = 8,
    ) -> None:
        self.csv_path = Path(csv_path)
        self._target_image_size = target_image_size

    @property
    def name(self) -> str:
        return "game_feedback"

    @property
    def native_image_size(self) -> tuple[int, int]:
        return (self._target_image_size, self._target_image_size)

    @property
    def class_labels(self) -> list[str]:
        # This adapter is mainly for loading raw feedback now.
        # Label vocabulary can be aligned later by the consuming trainer/config.
        return [str(i) for i in range(10)]

    def load_dataframe(self) -> pd.DataFrame:
        """
        Load and validate the raw game-feedback CSV.
        """
        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Game feedback file not found: {self.csv_path}"
            )

        df = pd.read_csv(self.csv_path)

        required_cols = {
            "source_type",
            "trained_dataset_name",
            "vocab_mode",
            "target_image_size",
            "expected_text",
            "predicted_text",
            "is_correct",
            "confidence",
            "was_blank",
            "inference_source",
        }

        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(
                f"Game feedback CSV is missing required columns: {sorted(missing)}"
            )

        return df

    def load(self) -> DatasetBundle:
        """
        Convert game feedback into a DatasetBundle.

        This simple first version:
        - uses expected_text as the true label
        - assumes single-digit labels only
        - ignores rows where expected_text is not a single digit
        """
        df = self.load_dataframe()

        pixel_cols = [c for c in df.columns if c.startswith("px_")]
        expected_features = self._target_image_size * self._target_image_size

        if len(pixel_cols) != expected_features:
            raise ValueError(
                f"Expected {expected_features} pixel columns for "
                f"{self._target_image_size}x{self._target_image_size} images, "
                f"found {len(pixel_cols)}."
            )

        # Only keep rows that are true single-digit labels for now.
        valid_mask = df["expected_text"].astype(str).str.fullmatch(r"[0-9]")
        df_valid = df[valid_mask].copy()

        X = df_valid[pixel_cols].values.astype(np.float32)
        y = df_valid["expected_text"].astype(int).values.astype(int)

        return DatasetBundle(
            name=self.name,
            X=X,
            y=y,
            native_image_size=self.native_image_size,
            class_labels=self.class_labels,
        )