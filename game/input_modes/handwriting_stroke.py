from __future__ import annotations

"""
Stroke-by-stroke handwriting input mode for Brain Train.

This module defines the logic for a symbol-at-a-time handwriting flow:
- one completed stroke is treated as one symbol attempt
- the recognizer returns a symbol string
- the symbol is appended to the shared engine input buffer
- when the expected symbol count is reached, the mode can auto-submit

Important:
this mode does NOT own the canvas itself.
The UI layer is responsible for:
- capturing stroke images
- running recognition
- passing recognized symbol text into this mode
"""

from game.engine import (
    append_recognized_symbol,
    should_auto_submit_buffer,
    try_submit_current_buffer,
)
from game.input_modes.base_input_mode import BaseInputMode, InputModeResult


class HandwritingStrokeInputMode(BaseInputMode):
    """
    Stroke-by-stroke handwriting input mode.

    Current version assumptions:
    - digits only
    - one recognized digit per completed stroke
    - version 1 game answers are whole numbers
    """

    def __init__(self) -> None:
        """Initialize local text tracking for the assembled buffer view."""
        self._current_text = ""

    @property
    def mode_name(self) -> str:
        """Stable name used by the rest of the app to identify this mode."""
        return "handwriting_stroke"

    def reset(self) -> None:
        """
        Clear the locally tracked assembled text.

        Note:
        the shared game-engine input buffer is still the true source of state.
        This local field is mainly for returning current interpreted text cleanly.
        """
        self._current_text = ""

    def get_current_text(self) -> str:
        """Return the locally tracked assembled text."""
        return self._current_text

    def process(
        self,
        recognized_symbol: str,
        submitted_qid: int | None = None,
        confidence: float | None = None,
        confidence_threshold: float = 0.50,
    ) -> InputModeResult:
        """
        Process one recognized symbol from a completed handwriting stroke.

        Parameters
        ----------
        recognized_symbol:
            Recognized symbol text, e.g. "1" or "7".

        submitted_qid:
            Current question ID, needed only if auto-submit is triggered.

        confidence:
            Optional recognition confidence score from 0 to 1.

        confidence_threshold:
            If confidence is provided and falls below this threshold,
            the symbol is treated as uncertain and is not committed.
        """
        symbol = recognized_symbol.strip()

        if symbol == "":
            return InputModeResult(
                interpreted_text=self._current_text,
                interpreted_value=None,
                is_complete=False,
                is_uncertain=True,
                message="No symbol was detected. Try again.",
            )

        if confidence is not None and confidence < confidence_threshold:
            return InputModeResult(
                interpreted_text=self._current_text,
                interpreted_value=None,
                is_complete=False,
                is_uncertain=True,
                message=(
                    f"Recognition confidence too low ({confidence:.3f}). "
                    "Try that digit again."
                ),
            )

        # Version 1 accepts exactly one digit per stroke.
        if not symbol.isdigit() or len(symbol) != 1:
            return InputModeResult(
                interpreted_text=self._current_text,
                interpreted_value=None,
                is_complete=False,
                is_uncertain=True,
                message="Only single digits 0-9 are supported in stroke mode for version 1.",
            )

        updated_text = append_recognized_symbol(symbol)
        self._current_text = updated_text

        # If the expected answer length has not been reached yet,
        # return the partial buffer and wait for the next stroke.
        if not should_auto_submit_buffer():
            return InputModeResult(
                interpreted_text=updated_text,
                interpreted_value=None,
                is_complete=False,
                is_uncertain=False,
                message=f"Accepted digit '{symbol}'. Waiting for more input.",
            )

        # The buffer is complete. If no qid was supplied, just return a
        # parse-ready result and let the caller decide when to submit.
        if submitted_qid is None:
            try:
                value = int(updated_text)
            except ValueError:
                return InputModeResult(
                    interpreted_text=updated_text,
                    interpreted_value=None,
                    is_complete=True,
                    is_uncertain=True,
                    message="Buffer is complete but could not be parsed as a whole number.",
                )

            return InputModeResult(
                interpreted_text=updated_text,
                interpreted_value=value,
                is_complete=True,
                is_uncertain=False,
                message="Buffer complete. Ready to submit.",
            )

        # If a qid is present, attempt the actual engine submission now.
        success = try_submit_current_buffer(submitted_qid)

        if not success:
            return InputModeResult(
                interpreted_text=updated_text,
                interpreted_value=None,
                is_complete=True,
                is_uncertain=True,
                message="Buffer complete, but submission failed during parsing.",
            )

        try:
            value = int(updated_text)
        except ValueError:
            value = None

        return InputModeResult(
            interpreted_text=updated_text,
            interpreted_value=value,
            is_complete=True,
            is_uncertain=False,
            message="Digit accepted and answer auto-submitted.",
        )