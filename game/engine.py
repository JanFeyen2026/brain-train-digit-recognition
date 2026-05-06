from __future__ import annotations

"""
Core gameplay engine for the Brain Train game.

This module owns:
- question lifecycle
- answer submission
- timer checks
- rush-mode end conditions
- score/streak updates
- answer-history recording
- input-buffer assembly helpers for handwriting modes

This module should contain gameplay rules and state transitions,
but not Streamlit layout/rendering details.
"""

import time

import streamlit as st

from game.questions import generate_question
from game.state import clear_input_buffer, push_history_item, reset_run_state


def trigger_audio_event(event_name: str) -> None:
    """
    Update session-state audio event fields so the UI layer can react.

    We bump the sequence number so repeated identical events still register
    as a fresh event on the front-end side.
    """
    if "last_audio_event_seq" in st.session_state:
        st.session_state.last_audio_event = event_name
        st.session_state.last_audio_event_seq += 1


def get_question_time_remaining() -> int:
    """
    Return the remaining seconds for the current per-question timer.
    """
    if st.session_state.question_start_time is None:
        return st.session_state.question_time_limit

    elapsed = time.time() - st.session_state.question_start_time
    return max(0, st.session_state.question_time_limit - int(elapsed))


def get_rush_time_remaining() -> int:
    """
    Return the remaining seconds for rush mode.
    """
    if st.session_state.rush_start_time is None:
        return st.session_state.rush_time_limit

    elapsed = time.time() - st.session_state.rush_start_time
    return max(0, st.session_state.rush_time_limit - int(elapsed))


def is_game_started() -> bool:
    """Small helper to make engine guards easier to read."""
    return bool(st.session_state.started)


def is_rush_mode_expired() -> bool:
    """Return True if rush mode is active and the rush timer has ended."""
    return (
        st.session_state.play_mode == "Rush Mode"
        and get_rush_time_remaining() <= 0
    )


def is_question_timer_expired() -> bool:
    """Return True if per-question timing is active and the timer has ended."""
    return (
        st.session_state.play_mode == "Question Timer"
        and get_question_time_remaining() <= 0
    )


def set_expected_answer_state(answer_value: int) -> None:
    """
    Populate the expected-answer fields used by keyboard mode now
    and handwriting modes later.

    This keeps all answer-entry modes aligned around one shared notion of
    what the target answer should look like as text.
    """
    answer_text = str(answer_value)

    st.session_state.expected_answer_text = answer_text
    st.session_state.expected_symbol_count = len(answer_text)
    st.session_state.current_input_buffer = ""
    st.session_state.last_recognized_symbol = ""
    st.session_state.input_complete = False


def next_question() -> None:
    """
    Generate and store the next question.

    This resets per-question timing and refreshes the expected-answer metadata
    used by keyboard and handwriting input flows.
    """
    q = generate_question(
        st.session_state.game_mode,
        st.session_state.difficulty,
    )

    st.session_state.current_question = q.prompt
    st.session_state.current_answer = q.answer
    st.session_state.question_start_time = time.time()
    st.session_state.question_id += 1
    st.session_state.feedback = ""
    st.session_state.timeout_processed_for_qid = None

    set_expected_answer_state(q.answer)


def start_new_game() -> None:
    """
    Reset the current run and begin a new game session.
    """
    reset_run_state()
    st.session_state.started = True

    # Audio/UI layers may use this flag to mute end-of-game sound behavior.
    st.session_state.is_game_over_silent = False

    if st.session_state.play_mode == "Rush Mode":
        st.session_state.rush_start_time = time.time()
    else:
        st.session_state.rush_start_time = None

    next_question()


def end_rush_game() -> None:
    """
    Mark rush mode as ended and conclude the active game.
    """
    st.session_state.rush_game_over = True
    st.session_state.started = False
    st.session_state.is_game_over_silent = True


def process_timeout_and_advance() -> None:
    """
    Handle a timeout exactly once for the current question.

    This records the timeout in history, resets streak, plays the wrong-answer
    sound, and advances unless rush mode has already ended.
    """
    qid = st.session_state.question_id

    # Guard against double-processing the same timed-out question.
    if st.session_state.timeout_processed_for_qid == qid:
        return

    elapsed = time.time() - st.session_state.question_start_time

    st.session_state.attempts += 1
    st.session_state.streak = 0
    st.session_state.feedback = (
        f"time expired. correct answer: {st.session_state.current_answer}"
    )

    trigger_audio_event("wrong")

    push_history_item(
        {
            "question": st.session_state.current_question,
            "your_answer": "[no answer]",
            "correct_answer": st.session_state.current_answer,
            "result": "timeout",
            "time_sec": round(elapsed, 2),
        }
    )

    st.session_state.timeout_processed_for_qid = qid

    if is_rush_mode_expired():
        end_rush_game()
        return

    next_question()


def submit_answer_value(answer_value: int, submitted_qid: int) -> None:
    """
    Submit a numeric answer to the gameplay engine.

    Args:
        answer_value: Parsed integer answer from keyboard or handwriting input.
        submitted_qid: Question ID captured at submit time to prevent stale submits.
    """
    if not is_game_started():
        return

    # Reject submits from an older question after reruns or delayed UI events.
    if submitted_qid != st.session_state.question_id:
        return

    if is_rush_mode_expired():
        end_rush_game()
        return

    if is_question_timer_expired():
        process_timeout_and_advance()
        return

    elapsed = time.time() - st.session_state.question_start_time
    is_correct = answer_value == st.session_state.current_answer

    st.session_state.attempts += 1

    if is_correct:
        st.session_state.score += 1
        st.session_state.streak += 1
        st.session_state.best_streak = max(
            st.session_state.best_streak,
            st.session_state.streak,
        )
        result_text = "correct."
        trigger_audio_event("correct")
    else:
        st.session_state.streak = 0
        result_text = f"wrong. correct answer: {st.session_state.current_answer}"
        trigger_audio_event("wrong")

    push_history_item(
        {
            "question": st.session_state.current_question,
            "your_answer": str(answer_value),
            "correct_answer": st.session_state.current_answer,
            "result": "correct" if is_correct else "wrong",
            "time_sec": round(elapsed, 2),
        }
    )

    st.session_state.feedback = result_text
    st.session_state.timeout_processed_for_qid = None
    st.session_state.input_complete = True

    if is_rush_mode_expired():
        end_rush_game()
        return

    next_question()


def submit_answer_text(user_input: str, submitted_qid: int) -> None:
    """
    Keyboard-friendly wrapper around the numeric submission path.

    Version 1 accepts whole-number answers only.
    """
    if not is_game_started():
        return

    if submitted_qid != st.session_state.question_id:
        return

    if is_rush_mode_expired():
        end_rush_game()
        return

    if is_question_timer_expired():
        process_timeout_and_advance()
        return

    user_input = user_input.strip()

    if user_input == "":
        st.session_state.feedback = "please enter an answer."
        return

    try:
        answer_value = int(user_input)
    except ValueError:
        st.session_state.feedback = "whole numbers only for version 1."
        return

    submit_answer_value(answer_value, submitted_qid)


def append_recognized_symbol(symbol_text: str) -> str:
    """
    Append one recognized symbol to the current input buffer.

    Returns the updated buffer text so callers can render it immediately.
    """
    st.session_state.current_input_buffer += symbol_text
    st.session_state.last_recognized_symbol = symbol_text

    if len(st.session_state.current_input_buffer) >= st.session_state.expected_symbol_count:
        st.session_state.input_complete = True

    return st.session_state.current_input_buffer


def backspace_input_buffer() -> str:
    """
    Remove the most recent symbol from the current input buffer.

    Returns the updated buffer text so callers can re-render it immediately.
    """
    if st.session_state.current_input_buffer:
        st.session_state.current_input_buffer = st.session_state.current_input_buffer[:-1]

    st.session_state.last_recognized_symbol = ""
    st.session_state.input_complete = (
        len(st.session_state.current_input_buffer) >= st.session_state.expected_symbol_count
        and st.session_state.expected_symbol_count > 0
    )

    return st.session_state.current_input_buffer


def clear_current_input() -> None:
    """
    Clear the currently assembled user input.

    This is a small wrapper so callers do not need to know where the buffer
    reset logic actually lives.
    """
    clear_input_buffer()


def should_auto_submit_buffer() -> bool:
    """
    Return True when the current input buffer has reached the expected
    symbol count for the answer.
    """
    if st.session_state.expected_symbol_count <= 0:
        return False

    return len(st.session_state.current_input_buffer) == st.session_state.expected_symbol_count


def try_submit_current_buffer(submitted_qid: int) -> bool:
    """
    Attempt to submit the current input buffer as an integer.

    Returns:
        True if submission succeeded.
        False if the buffer was empty or could not be parsed.
    """
    buffer_text = st.session_state.current_input_buffer.strip()

    if buffer_text == "":
        return False

    try:
        answer_value = int(buffer_text)
    except ValueError:
        st.session_state.feedback = (
            "could not interpret the current input buffer as a whole number."
        )
        return False

    submit_answer_value(answer_value, submitted_qid)
    return True