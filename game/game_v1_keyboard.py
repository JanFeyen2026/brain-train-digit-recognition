from __future__ import annotations

"""
Keyboard-input version of the Brain Train game.

This app keeps the input flow simple:
- the user types a whole-number answer
- the keyboard input mode validates/parses it
- the shared engine handles correctness, scoring, and progression
"""

import sys
import time
from pathlib import Path

import streamlit as st

# Ensure the project root is importable when this file is run directly.
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from game.engine import submit_answer_value
from game.input_modes.keyboard import KeyboardInputMode
from game.shared.base_game_app import BaseBrainTrainApp


class BrainTrainKeyboardApp(BaseBrainTrainApp):
    """Concrete Brain Train app that uses keyboard entry."""
    page_title = "brain train math game"
    intro_text = "version 1 uses keyboard entry. the game shell accepts handwriting input."
    input_mode_name = "keyboard"

    def __init__(self) -> None:
        """Create the keyboard input-mode adapter."""
        self.keyboard_mode = KeyboardInputMode()

    def render_input_panel(self) -> None:
        """
        Render the keyboard-answer input panel.

        This panel supports:
        - submit-on-enter via text_input on_change
        - explicit submit via button
        - simple autofocus via a tiny HTML helper
        """
        current_qid = st.session_state.question_id
        input_key = f"answer_input_{current_qid}"

        def submit_from_text(text_value: str) -> None:
            """
            Validate/process raw text and submit if complete.

            Using a small local helper keeps the Enter path and button path
            consistent with each other.
            """
            result = self.keyboard_mode.process(text_value)

            if result.is_complete and result.interpreted_value is not None:
                submit_answer_value(result.interpreted_value, current_qid)
            else:
                st.session_state.feedback = result.message

        def handle_enter_submission() -> None:
            """Handle submit-on-enter from the text input widget."""
            user_val = st.session_state[input_key]
            submit_from_text(user_val)

        raw_text = st.text_input(
            "type your answer",
            key=input_key,
            placeholder="whole number only",
            on_change=handle_enter_submission,
        )

        # Optional autofocus helper for keyboard-friendly UX.
        hook_path = Path(__file__).resolve().parent / "ui" / "focus_input.html"
        if hook_path.exists():
            with open(hook_path, "r", encoding="utf-8") as f:
                template = f.read()
                # __STAMP__ gives each rerun a unique value so the script re-executes.
                js = template.replace("__STAMP__", str(time.time()))
                st.components.v1.html(js, height=0)

        if st.button("submit answer", use_container_width=True, key=f"submit_btn_{current_qid}"):
            submit_from_text(raw_text)
            st.rerun()


if __name__ == "__main__":
    app = BrainTrainKeyboardApp()
    app.run()