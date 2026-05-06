from __future__ import annotations

"""
Base abstractions for game answer-input modes.

This module defines:
- InputModeResult: the shared result object returned by all input modes
- BaseInputMode: the abstract contract for keyboard and handwriting modes

The main design idea is that the game engine should not need to care
how an answer was collected. It only needs a structured result saying:
- what text was interpreted
- whether it is complete
- whether it is uncertain
- whether it can be submitted
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class InputModeResult:
    """
    Standard result container for any answer-input mode.

    Attributes:
        interpreted_text:
            The symbol sequence assembled so far.
            Examples:
            - "7"
            - "12"
            - later "-12.5"
            - later "3/4"

        interpreted_value:
            Parsed value if the mode can convert the text into the current
            expected game answer type.
            For version 1, this will usually be an int.

        is_complete:
            True when the mode believes the answer is ready to submit.

        is_uncertain:
            True when recognition or parsing is too weak and the player
            should retry.

        message:
            Optional status or UI message for the player/app.
    """
    interpreted_text: str = ""
    interpreted_value: Any = None
    is_complete: bool = False
    is_uncertain: bool = False
    message: str = ""


class BaseInputMode(ABC):
    """
    Base abstraction for all answer-input modes.

    Current / future examples:
    - keyboard text entry
    - handwriting stroke-by-stroke auto-submit
    - handwriting full-canvas explicit-submit

    Important idea:
    The game engine should not care how the answer was collected.
    It should only care when an input mode says:
    - here is the interpreted answer
    - it is complete
    - submit it now
    """

    @property
    @abstractmethod
    def mode_name(self) -> str:
        """
        Return the stable name for this input mode.
        """
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        """
        Reset any internal mode state.

        Examples:
        - clear current input buffer
        - clear cached recognition results
        - clear uncertainty flags
        """
        raise NotImplementedError

    @abstractmethod
    def get_current_text(self) -> str:
        """
        Return the currently assembled input as text.

        Examples:
        - ""
        - "1"
        - "12"
        """
        raise NotImplementedError

    @abstractmethod
    def process(self, *args, **kwargs) -> InputModeResult:
        """
        Main mode-specific processing entry point.

        Keyboard mode example:
        - read text input
        - validate it
        - parse to int

        Handwriting stroke mode example:
        - take latest completed stroke image
        - recognize one symbol
        - append it to the buffer
        - determine whether expected length is reached

        Handwriting canvas-submit mode example:
        - segment the full canvas
        - recognize all symbols
        - assemble final answer text
        """
        raise NotImplementedError