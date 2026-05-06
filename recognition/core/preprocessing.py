from __future__ import annotations

"""
Image preprocessing pipeline for handwritten symbol recognition.

This module owns the canonical PIL-image preprocessing flow used by the
ML inference side:

- convert to grayscale
- optionally invert
- crop to visible content
- pad to square
- resize to the configured target size
- convert to a scaled numeric array

This should be the main place where image-to-feature preparation lives.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image, ImageOps


@dataclass
class PreprocessResult:
    """
    Structured result returned by the image preprocessor.

    Attributes:
        image_resized:
            Final resized PIL image used for model input.

        array_2d:
            2D numeric array representation of the resized image.

        array_flat:
            Flattened 2D array shaped for sklearn-style model input.

        original_size:
            Original PIL image size before preprocessing.

        target_size:
            Final square target size.

        was_blank:
            Whether the image appeared to have no visible content.

        warning:
            Optional informational warning about preprocessing conditions.
    """
    image_resized: Image.Image
    array_2d: np.ndarray
    array_flat: np.ndarray
    original_size: tuple[int, int]
    target_size: tuple[int, int]
    was_blank: bool
    warning: Optional[str] = None


class ImagePreprocessor:
    """
    Canonical preprocessor for PIL handwriting images.
    """

    def __init__(
        self,
        target_size: int,
        invert: bool = True,
        pad_margin: int = 24,
        scale_max_value: float = 16.0,
    ) -> None:
        self.target_size = target_size
        self.invert = invert
        self.pad_margin = pad_margin
        self.scale_max_value = scale_max_value

    def _prepare_grayscale(self, img: Image.Image) -> Image.Image:
        """
        Convert an input image to grayscale and optionally invert it.

        Inversion is useful when the drawing should become bright foreground
        on a dark background, matching the model's expected input style.
        """
        gray = img.convert("L")
        if self.invert:
            gray = ImageOps.invert(gray)
        return gray

    def _crop_to_content(self, img_gray: Image.Image) -> tuple[Image.Image, bool]:
        """
        Crop to the visible-content bounding box.

        Returns:
            (cropped_image, was_blank)
        """
        bbox = img_gray.getbbox()
        if bbox is None:
            blank = Image.new("L", (self.target_size, self.target_size), 0)
            return blank, True
        return img_gray.crop(bbox), False

    def _pad_to_square(self, cropped: Image.Image) -> Image.Image:
        """
        Pad the cropped content into a square canvas before resizing.

        This helps preserve relative shape instead of stretching unevenly.
        """
        w, h = cropped.size
        side = max(w, h) + self.pad_margin
        square = Image.new("L", (side, side), 0)

        paste_x = (side - w) // 2
        paste_y = (side - h) // 2
        square.paste(cropped, (paste_x, paste_y))

        return square

    def _resize(self, img: Image.Image) -> Image.Image:
        """
        Resize the padded image to the final target size.
        """
        return img.resize(
            (self.target_size, self.target_size),
            Image.Resampling.LANCZOS,
        )

    def _to_scaled_array(self, img_resized: Image.Image) -> np.ndarray:
        """
        Convert the resized PIL image into a scaled float array.
        """
        arr = np.array(img_resized, dtype=np.float32)
        arr = (arr / 255.0) * self.scale_max_value
        return arr

    def preprocess_pil(self, img: Image.Image) -> PreprocessResult:
        """
        Run the full preprocessing pipeline on a PIL image.
        """
        original_size = img.size
        warning = None

        gray = self._prepare_grayscale(img)
        cropped, was_blank = self._crop_to_content(gray)

        if was_blank:
            arr_2d = np.zeros(
                (self.target_size, self.target_size),
                dtype=np.float32,
            )
            arr_flat = arr_2d.reshape(1, -1)

            return PreprocessResult(
                image_resized=cropped,
                array_2d=arr_2d,
                array_flat=arr_flat,
                original_size=original_size,
                target_size=(self.target_size, self.target_size),
                was_blank=True,
                warning="Input image appears blank.",
            )

        if original_size != (self.target_size, self.target_size):
            warning = (
                f"Input image size {original_size} differs from target "
                f"{(self.target_size, self.target_size)}. "
                "Resizing may cause information loss."
            )

        square = self._pad_to_square(cropped)
        resized = self._resize(square)
        arr_2d = self._to_scaled_array(resized)
        arr_flat = arr_2d.reshape(1, -1)

        return PreprocessResult(
            image_resized=resized,
            array_2d=arr_2d,
            array_flat=arr_flat,
            original_size=original_size,
            target_size=(self.target_size, self.target_size),
            was_blank=False,
            warning=warning,
        )