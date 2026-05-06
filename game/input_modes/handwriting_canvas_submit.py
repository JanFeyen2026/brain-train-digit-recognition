from __future__ import annotations

"""
Full-canvas submit input mode for Brain Train.

This module represents a different handwriting interaction pattern from
stroke-by-stroke mode:

- the user draws the full answer on a canvas
- recognition happens only after explicit submit
- the recognizer/pipeline returns one interpreted answer string
- this mode validates/parses that final interpreted text

Important:
this mode does NOT own the canvas widget and does NOT perform segmentation.
It assumes the upstream recognizer/pipeline already handled:
- segmentation
- per-symbol recognition
- sequence reconstruction
"""

from game.input_modes.base_input_mode import BaseInputMode, InputModeResult


class HandwritingCanvasSubmitInputMode(BaseInputMode):
    """
    Full-canvas handwriting input mode.

    Current version assumptions:
    - whole-number answers only
    - the recognizer already reconstructed the final answer text
    """

    def __init__(self) -> None:
        """Initialize local tracking for the most recent interpreted text."""
        self._current_text = ""

    @property
    def mode_name(self) -> str:
        """Stable name used by the rest of the app to identify this mode."""
        return "handwriting_canvas"

    def reset(self) -> None:
        """Clear the locally tracked interpreted text."""
        self._current_text = ""

    def get_current_text(self) -> str:
        """Return the most recent interpreted text tracked by this mode."""
        return self._current_text

    def process(
        self,
        interpreted_text: str,
        confidence: float | None = None,
        confidence_threshold: float = 0.50,
    ) -> InputModeResult:
        """
        Process a full interpreted answer string from the canvas pipeline.

        Parameters
        ----------
        interpreted_text:
            Reconstructed answer text from the full-canvas recognizer.
            Examples:
            - "12"
            - "317"

        confidence:
            Optional overall confidence score from 0 to 1.

        confidence_threshold:
            If confidence is provided and falls below this threshold,
            the result is treated as uncertain.
        """
        text = interpreted_text.strip()
        self._current_text = text

        if text == "":
            return InputModeResult(
                interpreted_text="",
                interpreted_value=None,
                is_complete=False,
                is_uncertain=True,
                message="No answer was detected from the canvas.",
            )

        if confidence is not None and confidence < confidence_threshold:
            return InputModeResult(
                interpreted_text=text,
                interpreted_value=None,
                is_complete=False,
                is_uncertain=True,
                message=(
                    f"Canvas interpretation confidence too low ({confidence:.3f}). "
                    "Please try again."
                ),
            )

        # Version 1 accepts whole-number answers only.
        try:
            value = int(text)
        except ValueError:
            return InputModeResult(
                interpreted_text=text,
                interpreted_value=None,
                is_complete=False,
                is_uncertain=True,
                message="Canvas result could not be interpreted as a whole number.",
            )

        return InputModeResult(
            interpreted_text=text,
            interpreted_value=value,
            is_complete=True,
            is_uncertain=False,
            message="Canvas answer parsed successfully.",
        )