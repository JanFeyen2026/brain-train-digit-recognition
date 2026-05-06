from __future__ import annotations

"""
Keyboard input mode for Brain Train.

This module defines the simplest input mode in the project:
- raw text comes in from the UI
- the text is validated
- version 1 accepts whole-number answers only
- the mode returns a structured InputModeResult

Important:
this class interprets input, but it does NOT submit answers to the engine.
The app layer decides when and how to submit.
"""

from game.input_modes.base_input_mode import BaseInputMode, InputModeResult


class KeyboardInputMode(BaseInputMode):
    """
    Keyboard-based answer input mode.

    This mode is intentionally simple:
    - the user types text
    - we validate and parse it
    - if valid, we mark the result complete

    For version 1, answers must be whole numbers.
    """

    def __init__(self) -> None:
        """Initialize local text tracking for the current keyboard entry."""
        self._current_text = ""

    @property
    def mode_name(self) -> str:
        """Stable name used by the rest of the app to identify this mode."""
        return "keyboard"

    def reset(self) -> None:
        """Clear the currently tracked keyboard text."""
        self._current_text = ""

    def get_current_text(self) -> str:
        """Return the current keyboard text tracked by this mode."""
        return self._current_text

    def process(self, raw_text: str) -> InputModeResult:
        """
        Process keyboard input text.

        Version 1 assumptions:
        - whole-number answers only
        - empty input is not complete
        - invalid integer text is treated as uncertain/invalid
        """
        text = raw_text.strip()
        self._current_text = text

        if text == "":
            return InputModeResult(
                interpreted_text="",
                interpreted_value=None,
                is_complete=False,
                is_uncertain=False,
                message="Please enter an answer.",
            )

        try:
            value = int(text)
        except ValueError:
            return InputModeResult(
                interpreted_text=text,
                interpreted_value=None,
                is_complete=False,
                is_uncertain=True,
                message="Whole numbers only for version 1.",
            )

        return InputModeResult(
            interpreted_text=text,
            interpreted_value=value,
            is_complete=True,
            is_uncertain=False,
            message="Keyboard input parsed successfully.",
        )