from __future__ import annotations

"""
Session-state helpers for the Brain Train game.

This module owns:
- the default values for game/session state
- initialization of missing Streamlit session keys
- reset helpers for a fresh run
- small helpers for feedback/history/input buffer state

This module should stay focused on state shape and state reset behavior.
It should not contain gameplay rules or UI rendering logic.
"""

from dataclasses import asdict, dataclass, field

import streamlit as st


@dataclass
class GameStateDefaults:
    # -------------------------------------------------
    # CORE GAME STATUS
    # -------------------------------------------------
    # Whether a game session is currently active.
    started: bool = False

    # Score tracking for the current run.
    score: int = 0
    attempts: int = 0
    streak: int = 0
    best_streak: int = 0

    # -------------------------------------------------
    # USER-SELECTABLE SETTINGS
    # -------------------------------------------------
    # Current math mode shown in the game.
    # Examples: "Addition", "Subtraction", "Multiplication"
    game_mode: str = "Addition"

    # Current difficulty level.
    difficulty: str = "Easy"

    # Current timing/play style.
    # Examples:
    # - "Question Timer"
    # - "Rush Mode"
    play_mode: str = "Question Timer"

    # Time settings controlled by the user.
    question_time_limit: int = 10
    rush_time_limit: int = 60

    # -------------------------------------------------
    # TIMER STATE
    # -------------------------------------------------
    # Wall-clock timestamp for the current question start.
    question_start_time: float | None = None

    # Wall-clock timestamp for the rush-mode start.
    rush_start_time: float | None = None

    # Whether rush mode has ended.
    rush_game_over: bool = False

    # -------------------------------------------------
    # CURRENT QUESTION STATE
    # -------------------------------------------------
    # Rendered prompt shown to the player, e.g. "8 + 4"
    current_question: str | None = None

    # True numeric answer for the current question.
    current_answer: int | None = None

    # Monotonic question ID used to reject stale submissions.
    question_id: int = 0

    # -------------------------------------------------
    # FEEDBACK / HISTORY
    # -------------------------------------------------
    # User-visible feedback after a submit or timeout.
    feedback: str = ""

    # Most recent answers, newest first.
    history: list[dict] = field(default_factory=list)

    # Prevents the same timeout from being processed twice.
    timeout_processed_for_qid: int | None = None

    # -------------------------------------------------
    # INPUT-ASSEMBLY STATE
    # -------------------------------------------------
    # Expected answer as text.
    # This lets keyboard and handwriting modes share a common target.
    # Examples:
    # - 12   -> "12"
    # - 7    -> "7"
    # Later:
    # - -12  -> "-12"
    # - 3.5  -> "3.5"
    expected_answer_text: str = ""

    # Number of expected symbols in the answer text.
    expected_symbol_count: int = 0

    # Current assembled user input.
    # Especially useful for symbol-by-symbol handwriting input.
    current_input_buffer: str = ""

    # Most recently recognized symbol.
    last_recognized_symbol: str = ""

    # Whether the current input mode believes entry is complete.
    input_complete: bool = False

    # Current input mode.
    # Examples:
    # - "keyboard"
    # - "handwriting_stroke"
    # - "handwriting_canvas"
    input_mode: str = "keyboard"

    def to_dict(self) -> dict:
        """Return defaults as a plain dictionary for session-state initialization."""
        return asdict(self)


DEFAULTS = GameStateDefaults()


def init_game_state() -> None:
    """
    Initialize Streamlit session state with default values.

    Only missing keys are created. This is important in Streamlit because
    reruns happen often, and we do not want to overwrite user settings or
    live session values on every rerun.
    """
    defaults = DEFAULTS.to_dict()
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_run_state() -> None:
    """
    Reset only the active game/run state.

    This intentionally preserves user-selected settings such as:
    - game_mode
    - difficulty
    - play_mode
    - timer settings
    - input_mode
    """
    # -----------------------------
    # core game status
    # -----------------------------
    st.session_state.started = False
    st.session_state.score = 0
    st.session_state.attempts = 0
    st.session_state.streak = 0
    st.session_state.best_streak = 0

    # -----------------------------
    # timer state
    # -----------------------------
    st.session_state.question_start_time = None
    st.session_state.rush_start_time = None
    st.session_state.rush_game_over = False

    # -----------------------------
    # current question state
    # -----------------------------
    st.session_state.current_question = None
    st.session_state.current_answer = None
    st.session_state.question_id = 0

    # -----------------------------
    # feedback / history
    # -----------------------------
    st.session_state.feedback = ""
    st.session_state.history = []
    st.session_state.timeout_processed_for_qid = None

    # -----------------------------
    # input-assembly state
    # -----------------------------
    clear_input_buffer()
    st.session_state.expected_answer_text = ""
    st.session_state.expected_symbol_count = 0


def clear_feedback_state() -> None:
    """Clear only the user-visible feedback text."""
    st.session_state.feedback = ""


def clear_input_buffer() -> None:
    """
    Clear the current input buffer and related symbol-entry state.

    This is useful when:
    - moving to a new question
    - retrying input
    - resetting handwriting assembly state
    """
    st.session_state.current_input_buffer = ""
    st.session_state.last_recognized_symbol = ""
    st.session_state.input_complete = False


def push_history_item(item: dict) -> None:
    """
    Add a new item to the top of the answer history.

    Newest items appear first so the most recent interaction is easiest to inspect.
    """
    if "history" not in st.session_state or st.session_state.history is None:
        st.session_state.history = []

    st.session_state.history.insert(0, item)