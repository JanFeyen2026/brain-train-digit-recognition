from __future__ import annotations

"""
Segmentation utilities for full-canvas multi-digit handwritten input.

This module is intentionally focused on one practical first use case:
- the user writes a whole positive integer on one canvas
- digits are laid out left-to-right
- the image is segmented into digit crops
- each crop can then be fed into the existing single-digit classifier

Current assumptions:
- digits are reasonably separated
- no negatives, decimals, or fractions yet
- no heavy touching/cursive digit chains
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

import numpy as np
from PIL import Image, ImageOps


@dataclass
class SegmentCrop:
    """
    One extracted segment from a full handwritten image.
    """
    image: Image.Image
    bbox: tuple[int, int, int, int]
    index: int


@dataclass
class SegmentationResult:
    """
    Result returned by the multi-digit segmenter.
    """
    segments: List[SegmentCrop]
    binary_image: np.ndarray
    projection: np.ndarray
    debug_notes: list[str]


class BaseSegmenter(ABC):
    """
    Base abstraction for image segmenters.
    """

    @abstractmethod
    def segment(self, img: Image.Image) -> SegmentationResult:
        raise NotImplementedError


class MultiDigitSegmenter(BaseSegmenter):
    """
    Simple left-to-right segmenter for multi-digit handwritten input.

    Strategy:
    1. convert image to grayscale
    2. invert so ink becomes bright foreground
    3. threshold to binary
    4. compute vertical column projection
    5. find contiguous x-ranges with ink
    6. crop each candidate region
    7. refine each crop vertically to its ink bounds
    """

    def __init__(
        self,
        threshold: int = 32,
        min_foreground_pixels_per_column: int = 1,
        min_segment_width: int = 3,
        min_segment_height: int = 6,
        crop_pad_x: int = 2,
        crop_pad_y: int = 2,
    ) -> None:
        self.threshold = threshold
        self.min_foreground_pixels_per_column = min_foreground_pixels_per_column
        self.min_segment_width = min_segment_width
        self.min_segment_height = min_segment_height
        self.crop_pad_x = crop_pad_x
        self.crop_pad_y = crop_pad_y

    def _prepare_binary(self, img: Image.Image) -> np.ndarray:
        """
        Convert PIL image to a binary foreground mask.

        Returns:
            uint8 array with values 0 or 1
        """
        gray = img.convert("L")
        inv = ImageOps.invert(gray)
        arr = np.array(inv, dtype=np.uint8)
        binary = (arr >= self.threshold).astype(np.uint8)
        return binary

    def _find_column_runs(self, projection: np.ndarray) -> list[tuple[int, int]]:
        """
        Find contiguous x-ranges where foreground ink exists.

        Returns:
            list of (start_x, end_x_exclusive)
        """
        runs: list[tuple[int, int]] = []
        in_run = False
        start = 0

        for x, count in enumerate(projection):
            has_ink = count >= self.min_foreground_pixels_per_column

            if has_ink and not in_run:
                start = x
                in_run = True
            elif not has_ink and in_run:
                runs.append((start, x))
                in_run = False

        if in_run:
            runs.append((start, len(projection)))

        return runs

    def _crop_segment(
        self,
        original_img: Image.Image,
        binary: np.ndarray,
        x0: int,
        x1: int,
        index: int,
    ) -> SegmentCrop | None:
        """
        Crop one candidate digit region and tighten its vertical bounds.
        """
        h, w = binary.shape

        left = max(0, x0 - self.crop_pad_x)
        right = min(w, x1 + self.crop_pad_x)

        slice_binary = binary[:, left:right]
        row_projection = slice_binary.sum(axis=1)

        nonzero_rows = np.where(row_projection > 0)[0]
        if len(nonzero_rows) == 0:
            return None

        top = max(0, int(nonzero_rows[0]) - self.crop_pad_y)
        bottom = min(h, int(nonzero_rows[-1]) + 1 + self.crop_pad_y)

        seg_w = right - left
        seg_h = bottom - top

        if seg_w < self.min_segment_width:
            return None
        if seg_h < self.min_segment_height:
            return None

        crop = original_img.crop((left, top, right, bottom))
        return SegmentCrop(
            image=crop,
            bbox=(left, top, right, bottom),
            index=index,
        )

    def segment(self, img: Image.Image) -> SegmentationResult:
        """
        Segment a full handwritten image into ordered digit crops.
        """
        debug_notes: list[str] = []

        binary = self._prepare_binary(img)
        projection = binary.sum(axis=0)

        runs = self._find_column_runs(projection)
        debug_notes.append(f"column runs found: {len(runs)}")

        segments: list[SegmentCrop] = []
        for x0, x1 in runs:
            seg = self._crop_segment(
                original_img=img,
                binary=binary,
                x0=x0,
                x1=x1,
                index=len(segments),
            )
            if seg is not None:
                segments.append(seg)

        debug_notes.append(f"valid segments kept: {len(segments)}")

        return SegmentationResult(
            segments=segments,
            binary_image=binary,
            projection=projection,
            debug_notes=debug_notes,
        )