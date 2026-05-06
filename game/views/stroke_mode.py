from __future__ import annotations

"""
Prototype / sandbox stroke-combat demo.

Important:
This file is intentionally separate from the main Brain Train runtime.
It is an experimental view that reuses the handwriting canvas and digit
recognition pipeline for a simple combat-style mini game.

Why keep it:
- useful for experimentation
- fun proof of concept for handwriting-as-action gameplay
- shows how the recognizer can power mechanics beyond quiz answering

Why not treat it as core architecture:
- it bypasses the shared Brain Train engine/state flow
- it loads ML artifacts directly
- it uses standalone game logic
- it is better understood as a demo/sandbox than a production path
"""

import sys
from pathlib import Path

import joblib
import streamlit as st

from recognition.core.config import ModelConfig
from recognition.core.utils import preprocess_pil_image
from game.ui.canvas_component import HandwritingCanvasComponent

# Ensure project root is importable when this file is run directly.
root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))


def play_submit_sound() -> None:
    """
    Play a temporary submit/cast sound.

    Note:
    This is a prototype shortcut using direct HTML audio injection.
    The main game uses the shared browser-side audio controller instead.
    """
    audio_html = """
        <audio autoplay>
            <source src="https://www.soundjay.com/buttons/button-09.wav" type="audio/wav">
        </audio>
    """
    st.markdown(audio_html, unsafe_allow_html=True)


def init_stroke_mode_state() -> None:
    """
    Initialize session state for this prototype combat mode.

    This state is intentionally separate from the main Brain Train state.
    """
    if "enemy_health" not in st.session_state:
        st.session_state.enemy_health = 50

    if "last_damage" not in st.session_state:
        st.session_state.last_damage = None


@st.cache_resource
def load_engine(cfg: ModelConfig):
    """
    Load and cache the local ML model and scaler for this prototype view.

    Caching avoids reloading artifacts on every Streamlit rerun.
    """
    model = joblib.load(cfg.current_model_path)
    scaler = joblib.load(cfg.current_scaler_path)
    return model, scaler


def render_enemy_status() -> None:
    """Render the current enemy HP and recent damage summary."""
    st.subheader(f"👹 Enemy Health: {st.session_state.enemy_health} HP")
    st.progress(max(0, st.session_state.enemy_health) / 50.0)

    if st.session_state.last_damage is not None:
        st.success(f"You cast a level {st.session_state.last_damage} spell!")


def render_victory_state() -> bool:
    """
    Render the victory screen if the enemy has been defeated.

    Returns:
        True if the game is over and the caller should stop.
        False otherwise.
    """
    if st.session_state.enemy_health > 0:
        return False

    st.balloons()
    st.success("Enemy Defeated! You win!")

    if st.button("Play Again"):
        st.session_state.enemy_health = 50
        st.session_state.last_damage = None
        st.rerun()

    return True


def apply_prediction_as_damage(prediction: str) -> None:
    """
    Convert a predicted symbol into combat damage.

    Version 1 behavior:
    - digits become spell damage
    - non-numeric predictions miss
    """
    try:
        damage = int(prediction)
        st.session_state.enemy_health -= damage
        st.session_state.last_damage = damage
    except ValueError:
        st.warning("You drew a symbol, not a number! Attack missed.")


def render_stroke_mode() -> None:
    """
    Render the prototype stroke-combat mini game.
    """
    st.title("⚔️ Stroke Mode: Combat")
    init_stroke_mode_state()

    cfg = ModelConfig(project_root=root_dir)

    try:
        model, scaler = load_engine(cfg)
    except Exception:
        st.error("ML weights missing. Please run the trainer first.")
        return

    render_enemy_status()

    if render_victory_state():
        return

    st.markdown("### Draw a number to cast a spell!")

    canvas = HandwritingCanvasComponent(project_root=root_dir)
    result = canvas.render(
        question_id=999,  # fixed ID is fine here because this is a standalone demo
        width=280,
        height=280,
        submit_label="Cast Spell!",
        clear_label="Clear",
    )

    # Only attack when the user explicitly submits a non-blank drawing.
    if result.submitted and result.has_drawing:
        play_submit_sound()

        X = preprocess_pil_image(result.pil_image, cfg.target_image_size)
        X_scaled = scaler.transform(X)

        pred_index = model.predict(X_scaled)[0]
        prediction = cfg.class_labels[int(pred_index)]

        apply_prediction_as_damage(prediction)
        st.rerun()


if __name__ == "__main__":
    st.set_page_config(page_title="Stroke Mode", layout="centered")
    render_stroke_mode()