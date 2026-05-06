from __future__ import annotations

"""
Data augmentation utilities for flattened handwritten image datasets.

This module supports two augmentation modes:

1. full
   - generate the full Cartesian product of all configured transforms

2. random
   - randomly sample a fixed number of transform combinations per image

Supported transform families:
- rotation
- x shift
- y shift
- scale
- thickness

Important design choice:
augmentation should be applied to TRAINING data only, not validation data.
"""

from dataclasses import dataclass
from itertools import product
import math
import random

import numpy as np
from PIL import Image, ImageFilter


@dataclass
class AugmentationConfig:
    """
    Configuration for dataset augmentation.

    Attributes:
        enabled:
            Whether augmentation is active.

        mode:
            Either:
            - "full"
            - "random"

        include_identity:
            Whether to include the identity transform
            (rotation=0, shifts=0, scale=1.0, thickness=0).

        rotation_values:
            Rotation values in degrees.

        x_shift_values:
            Horizontal translation values as FRACTIONS of image width.
            Example:
            -0.1 means shift left by 10% of width
             0.1 means shift right by 10% of width

        y_shift_values:
            Vertical translation values as FRACTIONS of image height.

        scale_values:
            Multiplicative zoom factors.
            Example:
            0.9 = zoom out 10%
            1.1 = zoom in 10%

        thickness_values:
            Integer thickness controls:
            -1 = slightly thinner
             0 = unchanged
             1 = slightly thicker

        random_samples_per_image:
            Number of transform combinations to sample per image
            when mode == "random".

        output_scale_max_value:
            Final scaled array range used by the project.
            The rest of the project currently uses 0..16 style values.
    """
    enabled: bool = False
    mode: str = "full"
    include_identity: bool = True

    rotation_values: list[float] | None = None
    x_shift_values: list[float] | None = None
    y_shift_values: list[float] | None = None
    scale_values: list[float] | None = None
    thickness_values: list[int] | None = None

    random_samples_per_image: int = 8
    output_scale_max_value: float = 16.0

    def __post_init__(self) -> None:
        if self.rotation_values is None:
            self.rotation_values = [-10.0, -5.0, 0.0, 5.0, 10.0]

        if self.x_shift_values is None:
            self.x_shift_values = [-0.1, 0.0, 0.1]

        if self.y_shift_values is None:
            self.y_shift_values = [-0.1, 0.0, 0.1]

        if self.scale_values is None:
            self.scale_values = [0.9, 1.0, 1.1]

        if self.thickness_values is None:
            self.thickness_values = [0]

        if self.mode not in {"full", "random"}:
            raise ValueError("Augmentation mode must be 'full' or 'random'.")

    @property
    def transform_grid_size(self) -> int:
        """Return the total number of transform combinations in full-grid mode."""
        return (
            len(self.rotation_values)
            * len(self.x_shift_values)
            * len(self.y_shift_values)
            * len(self.scale_values)
            * len(self.thickness_values)
        )


@dataclass(frozen=True)
class TransformSpec:
    """
    One concrete augmentation transform.
    """
    rotation_deg: float
    x_shift_frac: float
    y_shift_frac: float
    scale: float
    thickness: int


class DatasetAugmenter:
    """
    Augmenter for flattened image datasets.

    Expected input:
    - X shaped (n_samples, n_features)
    - each row corresponds to a flattened grayscale image
    - source_size gives the original 2D shape of each row
    """

    def __init__(
        self,
        config: AugmentationConfig,
        random_seed: int = 42,
    ) -> None:
        self.config = config
        self.rng = random.Random(random_seed)

    def _all_transforms(self) -> list[TransformSpec]:
        """
        Return the full Cartesian transform grid.
        """
        transforms = [
            TransformSpec(r, dx, dy, s, t)
            for r, dx, dy, s, t in product(
                self.config.rotation_values,
                self.config.x_shift_values,
                self.config.y_shift_values,
                self.config.scale_values,
                self.config.thickness_values,
            )
        ]

        if not self.config.include_identity:
            transforms = [
                t for t in transforms
                if not (
                    t.rotation_deg == 0.0
                    and t.x_shift_frac == 0.0
                    and t.y_shift_frac == 0.0
                    and t.scale == 1.0
                    and t.thickness == 0
                )
            ]

        return transforms

    def _sample_transforms(self) -> list[TransformSpec]:
        """
        Return a random subset of transforms.

        If random_samples_per_image is larger than the available unique grid,
        all transforms are returned.
        """
        all_transforms = self._all_transforms()

        if len(all_transforms) <= self.config.random_samples_per_image:
            return all_transforms

        return self.rng.sample(all_transforms, self.config.random_samples_per_image)

    def _transforms_for_mode(self) -> list[TransformSpec]:
        """
        Return the active transform list based on the configured mode.
        """
        if self.config.mode == "full":
            return self._all_transforms()
        return self._sample_transforms()

    def _row_to_pil(self, row: np.ndarray, source_size: tuple[int, int]) -> Image.Image:
        """
        Convert one flattened feature row into a PIL grayscale image.

        Assumes the row uses the project's common 0..16 style scaling.
        """
        arr = row.reshape(source_size).astype(np.float32)

        if arr.max() > arr.min():
            norm = (arr - arr.min()) / (arr.max() - arr.min())
        else:
            norm = np.zeros_like(arr)

        arr_uint8 = (norm * 255.0).astype(np.uint8)
        return Image.fromarray(arr_uint8, mode="L")

    def _pil_to_row(self, img: Image.Image) -> np.ndarray:
        """
        Convert a PIL grayscale image back into the project's flat feature style.
        """
        arr = np.array(img, dtype=np.float32)
        arr = (arr / 255.0) * self.config.output_scale_max_value
        return arr.reshape(-1).astype(np.float32)

    def _apply_geometric_transform(
        self,
        img: Image.Image,
        transform: TransformSpec,
    ) -> Image.Image:
        """
        Apply scale, rotation, and translation to a PIL image.

        The output keeps the same canvas size as the input.
        """
        w, h = img.size
        cx = w / 2.0
        cy = h / 2.0

        tx = transform.x_shift_frac * w
        ty = transform.y_shift_frac * h

        angle_rad = math.radians(transform.rotation_deg)
        cos_a = math.cos(angle_rad) * transform.scale
        sin_a = math.sin(angle_rad) * transform.scale

        a = cos_a
        b = sin_a
        d = -sin_a
        e = cos_a

        c = cx - a * cx - b * cy - tx
        f = cy - d * cx - e * cy - ty

        transformed = img.transform(
            (w, h),
            Image.Transform.AFFINE,
            data=(a, b, c, d, e, f),
            resample=Image.Resampling.BILINEAR,
            fillcolor=0,
        )

        return transformed

    def _apply_thickness_transform(
        self,
        img: Image.Image,
        thickness: int,
    ) -> Image.Image:
        """
        Apply mild thickness adjustment.

        thickness values:
        -1 -> slightly thinner
         0 -> unchanged
         1 -> slightly thicker

        This uses small Min/Max filters as a lightweight morphology-style
        approximation without bringing in heavier dependencies.
        """
        if thickness == 0:
            return img

        if thickness > 0:
            # Slight thickening
            return img.filter(ImageFilter.MaxFilter(size=3))

        # Slight thinning
        return img.filter(ImageFilter.MinFilter(size=3))

    def _apply_transform(self, img: Image.Image, transform: TransformSpec) -> Image.Image:
        """
        Apply the full transform pipeline:
        geometry first, thickness second.
        """
        transformed = self._apply_geometric_transform(img, transform)
        transformed = self._apply_thickness_transform(
            transformed,
            transform.thickness,
        )
        return transformed

    def augment_dataset(
        self,
        X: np.ndarray,
        y: np.ndarray,
        source_size: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Augment an entire dataset.

        Returns:
            (X_aug, y_aug)

        Notes:
        - If augmentation is disabled, returns the original inputs unchanged.
        - The label is preserved for all generated variants.
        """
        if not self.config.enabled:
            return X, y

        if X.ndim != 2:
            raise ValueError("X must be 2D with shape (n_samples, n_features).")

        transforms = self._transforms_for_mode()

        augmented_rows: list[np.ndarray] = []
        augmented_labels: list[int] = []

        for row, label in zip(X, y):
            pil_img = self._row_to_pil(row, source_size)

            for transform in transforms:
                transformed = self._apply_transform(pil_img, transform)
                augmented_rows.append(self._pil_to_row(transformed))
                augmented_labels.append(int(label))

        X_aug = np.stack(augmented_rows, axis=0).astype(np.float32)
        y_aug = np.array(augmented_labels, dtype=y.dtype)

        return X_aug, y_aug