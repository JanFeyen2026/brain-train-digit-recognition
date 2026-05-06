from __future__ import annotations

"""
Feature-space image resizer for flattened datasets.

This module is used when a dataset's native image size does not match the
configured target image size for the current model.

Example:
- MNIST native size = 28x28
- target model size = 8x8

In that case, this utility:
1. reshapes each flat feature row back into an image
2. resizes the image
3. flattens it again for training
"""

from dataclasses import dataclass
import warnings

import numpy as np
from PIL import Image


@dataclass
class ResizeResult:
    """
    Structured result returned after dataset resizing.
    """
    X_resized: np.ndarray
    source_size: tuple[int, int]
    target_size: tuple[int, int]
    warning_issued: bool


class FeatureResizer:
    """
    Utility for resizing flattened image datasets.
    """

    def __init__(self, resample=Image.Resampling.LANCZOS) -> None:
        self.resample = resample

    def resize_flattened_dataset(
        self,
        X: np.ndarray,
        source_size: tuple[int, int],
        target_size: tuple[int, int],
        warn_on_shrink: bool = True,
    ) -> ResizeResult:
        """
        Resize a 2D feature matrix where each row is a flattened image.

        Args:
            X:
                Array with shape (n_samples, n_features).

            source_size:
                Original image size for each row, e.g. (28, 28).

            target_size:
                Desired target image size, e.g. (8, 8).

            warn_on_shrink:
                Whether to warn when downsizing may lose information.

        Returns:
            ResizeResult containing the resized feature matrix and metadata.
        """
        if X.ndim != 2:
            raise ValueError("X must be 2D with shape (n_samples, n_features).")

        src_h, src_w = source_size
        tgt_h, tgt_w = target_size

        expected_features = src_h * src_w
        if X.shape[1] != expected_features:
            raise ValueError(
                f"Feature count mismatch: expected {expected_features} features for "
                f"source size {source_size}, but got {X.shape[1]}."
            )

        warning_issued = False
        if warn_on_shrink and (tgt_h < src_h or tgt_w < src_w):
            warnings.warn(
                f"Resizing from {source_size} to {target_size}. "
                "This may cause information loss.",
                UserWarning,
            )
            warning_issued = True

        resized_rows = []

        for row in X:
            img_arr = row.reshape(source_size).astype(np.float32)

            # Normalize per-image into 0..255 so PIL can resize it consistently.
            img_min = img_arr.min()
            img_max = img_arr.max()

            if img_max > img_min:
                norm = (img_arr - img_min) / (img_max - img_min)
            else:
                norm = np.zeros_like(img_arr)

            img_uint8 = (norm * 255.0).astype(np.uint8)
            pil_img = Image.fromarray(img_uint8, mode="L")

            pil_resized = pil_img.resize((tgt_w, tgt_h), self.resample)
            arr_resized = np.array(pil_resized, dtype=np.float32)

            # Rescale back into the project's common 0..16 style.
            arr_resized = (arr_resized / 255.0) * 16.0
            resized_rows.append(arr_resized.reshape(-1))

        X_resized = np.stack(resized_rows, axis=0).astype(np.float32)

        return ResizeResult(
            X_resized=X_resized,
            source_size=source_size,
            target_size=target_size,
            warning_issued=warning_issued,
        )