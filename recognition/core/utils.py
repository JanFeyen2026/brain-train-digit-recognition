from __future__ import annotations

"""
Miscellaneous shared helpers.

This module should stay small and focused on true utility functions.

Important:
`preprocess_pil_image()` is kept for backward compatibility with older callers,
but it now delegates to the canonical ImagePreprocessor so the project does not
quietly maintain two different preprocessing pipelines.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from recognition.core.preprocessing import ImagePreprocessor


def get_timestamp_string() -> str:
    """
    Generate a uniform timestamp string for project artifacts and reports.
    """
    return datetime.now().strftime("%b_%d_%Y_%H-%M-%S")


def preprocess_pil_image(img: Image.Image, target_size: int) -> np.ndarray:
    """
    Backward-compatible helper that preprocesses a PIL image into a flat array.

    This function exists because older parts of the project still call it
    directly. To avoid drift, it now routes through the canonical
    ImagePreprocessor used elsewhere in the ML stack.

    Returns:
        A flattened array shaped as (1, target_size * target_size).
    """
    preprocessor = ImagePreprocessor(
        target_size=target_size,
        invert=True,
        pad_margin=24,
        scale_max_value=16.0,
    )
    result = preprocessor.preprocess_pil(img)
    return result.array_flat


def load_web_hook(
    hook_filename: str,
    project_root: Path,
    variables: dict | None = None,
) -> str:
    """
    Read an external HTML/JS hook file and replace template placeholders.

    By convention, hook files live in `game/ui`.

    Args:
        hook_filename:
            File name of the hook to load.

        project_root:
            Root directory of the project.

        variables:
            Optional placeholder mapping. Each key replaces `__KEY__` in the file.

    Returns:
        The processed hook text, or an empty string if the file does not exist.
    """
    hook_path = project_root / "game" / "ui" / hook_filename

    if not hook_path.exists():
        return ""

    with open(hook_path, "r", encoding="utf-8") as f:
        content = f.read()

    if variables:
        for key, value in variables.items():
            content = content.replace(f"__{key}__", str(value))

    return content