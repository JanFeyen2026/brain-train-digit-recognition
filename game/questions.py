from __future__ import annotations

"""
Question-generation helpers for the Brain Train game.

This module owns:
- the Question data shape
- difficulty-based numeric bounds
- arithmetic question generation
- the public generate_question() dispatcher

Keep this module simple and deterministic in responsibility:
it should create questions, not manage game state or scoring.
"""

import random
from dataclasses import dataclass


@dataclass
class Question:
    """
    Simple question container.

    Attributes:
        prompt: Human-readable text shown to the user.
        answer: True numeric answer for the prompt.
    """
    prompt: str
    answer: int


def get_bounds_for_difficulty(difficulty: str) -> tuple[int, int]:
    """
    Return the inclusive numeric bounds used for addition/subtraction.

    The exact ranges are part of the game design and can be tuned later
    without changing the calling code.
    """
    if difficulty == "Easy":
        return 0, 9
    if difficulty == "Medium":
        return 0, 25
    return 0, 99


def generate_addition_question(difficulty: str) -> Question:
    """Generate one addition question for the requested difficulty."""
    low, high = get_bounds_for_difficulty(difficulty)
    a = random.randint(low, high)
    b = random.randint(low, high)
    return Question(prompt=f"{a} + {b}", answer=a + b)


def generate_subtraction_question(difficulty: str) -> Question:
    """
    Generate one subtraction question for the requested difficulty.

    We swap values when needed so the default version stays non-negative.
    That keeps version 1 simpler for whole-number input and recognition.
    """
    low, high = get_bounds_for_difficulty(difficulty)
    a = random.randint(low, high)
    b = random.randint(low, high)

    if b > a:
        a, b = b, a

    return Question(prompt=f"{a} - {b}", answer=a - b)


def generate_multiplication_question(difficulty: str) -> Question:
    """
    Generate one multiplication question for the requested difficulty.

    Multiplication uses its own tuned ranges rather than reusing the
    addition/subtraction bounds. This gives more control over difficulty.
    """
    if difficulty == "Easy":
        a = random.randint(0, 9)
        b = random.randint(0, 9)
    elif difficulty == "Medium":
        a = random.randint(0, 12)
        b = random.randint(0, 12)
    else:
        a = random.randint(0, 20)
        b = random.randint(0, 12)

    return Question(prompt=f"{a} × {b}", answer=a * b)


def generate_question(game_mode: str, difficulty: str) -> Question:
    """
    Dispatch to the correct question generator for the selected game mode.

    Safe fallback behavior defaults to addition so the game still works
    even if an unexpected mode string appears.
    """
    if game_mode == "Addition":
        return generate_addition_question(difficulty)

    if game_mode == "Subtraction":
        return generate_subtraction_question(difficulty)

    if game_mode == "Multiplication":
        return generate_multiplication_question(difficulty)

    # Safe fallback for unexpected game-mode values.
    return generate_addition_question(difficulty)