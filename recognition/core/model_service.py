from __future__ import annotations

"""
Shared inference service for the digit-recognition model.

This module owns:
- loading the current model/scaler artifacts
- preprocessing PIL input through the canonical pipeline
- running prediction and probability scoring
- mapping class indices back to configured labels

This file should stay the main inference entry point for PIL images.
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image

from recognition.core.config import ModelConfig
from recognition.core.preprocessing import ImagePreprocessor, PreprocessResult
from recognition.core.repository import ModelRepository


@dataclass
class PredictionResult:
    """
    Structured result returned by model inference.
    """
    predicted_label: str
    confidence: float
    probabilities: np.ndarray
    preprocess_result: PreprocessResult


class ModelService:
    """
    Inference wrapper around the current saved model artifacts.
    """

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.repo = ModelRepository(config)

        # Keep preprocessing aligned with the config's target image size.
        self.preprocessor = ImagePreprocessor(
            target_size=config.target_image_size,
            invert=True,
            pad_margin=24,
            scale_max_value=16.0,
        )

        self.model = None
        self.scaler = None

    def load_current_artifacts(self) -> None:
        """
        Load the current active model and scaler from the repository.
        Also align target image size with the saved scaler.
        """
        self.model, self.scaler = self.repo.load_current()

        expected_features = getattr(self.scaler, "n_features_in_", None)

        if expected_features is not None:
            inferred_size = int(np.sqrt(expected_features))

            if inferred_size * inferred_size != expected_features:
                raise ValueError(
                    f"Scaler expects {expected_features} features, "
                    "which is not a square image size."
                )

            self.config.target_image_size = inferred_size

            self.preprocessor = ImagePreprocessor(
                target_size=inferred_size,
                invert=True,
                pad_margin=24,
                scale_max_value=16.0,
            )

    def ensure_loaded(self) -> None:
        """
        Lazily load artifacts only when prediction is actually requested.
        """
        if self.model is None or self.scaler is None:
            self.load_current_artifacts()

    def _label_from_index(self, pred_idx: int) -> str:
        """
        Map a model class index to a configured human-readable label.

        Falls back to the raw index string if it is outside the configured
        class-label range.
        """
        if 0 <= pred_idx < len(self.config.class_labels):
            return self.config.class_labels[pred_idx]
        return str(pred_idx)

    def predict_from_pil(self, img: Image.Image) -> PredictionResult:
        """
        Predict a single label from a PIL image.
        """
        self.ensure_loaded()

        preprocess_result = self.preprocessor.preprocess_pil(img)
        X = preprocess_result.array_flat
        X_scaled = self.scaler.transform(X)

        pred_idx = int(self.model.predict(X_scaled)[0])
        probs = self.model.predict_proba(X_scaled)[0]
        confidence = float(np.max(probs))
        predicted_label = self._label_from_index(pred_idx)

        return PredictionResult(
            predicted_label=predicted_label,
            confidence=confidence,
            probabilities=probs,
            preprocess_result=preprocess_result,
        )

    def predict_top_k_from_pil(
        self,
        img: Image.Image,
        k: int = 3,
    ) -> list[tuple[str, float]]:
        """
        Return the top-k label/probability pairs for a PIL image.
        """
        result = self.predict_from_pil(img)

        probs = result.probabilities
        top_indices = np.argsort(probs)[::-1][:k]

        top_k: list[tuple[str, float]] = []
        for idx in top_indices:
            idx_int = int(idx)
            label = self._label_from_index(idx_int)
            top_k.append((label, float(probs[idx_int])))

        return top_k