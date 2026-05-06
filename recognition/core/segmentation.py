from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageOps


BoundingBox = Tuple[int, int, int, int]


@dataclass
class SegmentationResult:
    mask: np.ndarray
    boxes: list[BoundingBox]
    merged_boxes: list[BoundingBox]
    sorted_boxes: list[BoundingBox]


class Segmenter:
    def __init__(
        self,
        threshold: int = 40,
        min_pixels: int = 20,
        gap_threshold: int = 10,
    ):
        self.threshold = threshold
        self.min_pixels = min_pixels
        self.gap_threshold = gap_threshold

    def pil_to_binary_mask(self, img: Image.Image) -> np.ndarray:
        gray = img.convert("L")
        inv = ImageOps.invert(gray)
        arr = np.array(inv, dtype=np.uint8)
        mask = (arr > self.threshold).astype(np.uint8)
        return mask

    def connected_components(self, mask: np.ndarray) -> list[BoundingBox]:
        h, w = mask.shape
        visited = np.zeros_like(mask, dtype=bool)
        boxes: list[BoundingBox] = []

        neighbors = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        ]

        for y in range(h):
            for x in range(w):
                if mask[y, x] == 0 or visited[y, x]:
                    continue

                q = deque()
                q.append((y, x))
                visited[y, x] = True

                pixels = []
                y_min = y_max = y
                x_min = x_max = x

                while q:
                    cy, cx = q.popleft()
                    pixels.append((cy, cx))

                    if cy < y_min:
                        y_min = cy
                    if cy > y_max:
                        y_max = cy
                    if cx < x_min:
                        x_min = cx
                    if cx > x_max:
                        x_max = cx

                    for dy, dx in neighbors:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w:
                            if mask[ny, nx] == 1 and not visited[ny, nx]:
                                visited[ny, nx] = True
                                q.append((ny, nx))

                if len(pixels) >= self.min_pixels:
                    boxes.append((x_min, y_min, x_max + 1, y_max + 1))

        return boxes

    def merge_close_boxes(self, boxes: list[BoundingBox]) -> list[BoundingBox]:
        if not boxes:
            return []

        boxes = sorted(boxes, key=lambda b: b[0])
        merged = [list(boxes[0])]

        for box in boxes[1:]:
            x1, y1, x2, y2 = box
            mx1, my1, mx2, my2 = merged[-1]

            horizontal_gap = x1 - mx2
            vertical_overlap = not (y2 < my1 or y1 > my2)

            if horizontal_gap <= self.gap_threshold and vertical_overlap:
                merged[-1] = [
                    min(mx1, x1),
                    min(my1, y1),
                    max(mx2, x2),
                    max(my2, y2),
                ]
            else:
                merged.append([x1, y1, x2, y2])

        return [tuple(b) for b in merged]

    def sort_boxes_left_to_right(self, boxes: list[BoundingBox]) -> list[BoundingBox]:
        return sorted(boxes, key=lambda b: b[0])

    def segment(self, img: Image.Image) -> SegmentationResult:
        mask = self.pil_to_binary_mask(img)
        boxes = self.connected_components(mask)
        merged_boxes = self.merge_close_boxes(boxes)
        sorted_boxes = self.sort_boxes_left_to_right(merged_boxes)

        return SegmentationResult(
            mask=mask,
            boxes=boxes,
            merged_boxes=merged_boxes,
            sorted_boxes=sorted_boxes,
        )