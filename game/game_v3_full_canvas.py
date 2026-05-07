from __future__ import annotations

"""
Full-canvas handwriting version of the Brain Train game.

Purpose:
- let the player write the full numeric answer at once
- segment the canvas into digit crops
- reuse the existing single-digit recognizer for each crop
- reconstruct the final predicted answer left-to-right
- submit that answer through the shared game engine

Current version assumptions:
- positive integers only
- reasonably separated digits
- no negatives, decimals, or fractions yet
"""

import math
import sys
from pathlib import Path

import joblib
import numpy as np

# Needed for Streamlit Community Cloud deployment.
# When Streamlit runs a file inside game/, it may not automatically see
# the project root, so this adds the root folder to Python's import path.

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from recognition.core.config import ModelConfig
from recognition.core.model_service import ModelService
from recognition.core.multi_digit_segmentation import MultiDigitSegmenter
from game.engine import submit_answer_text
from game.shared.base_game_app import BaseBrainTrainApp
from game.ui.canvas_component import HandwritingCanvasComponent

# Ensure project root is importable when this file is run directly.
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))


class BrainTrainFullCanvasApp(BaseBrainTrainApp):
    """
    Brain Train app that accepts the full answer on one canvas.
    """

    page_title = "brain train math game"
    intro_text = "write the whole answer at once."
    input_mode_name = "handwriting_canvas"

    def __init__(self) -> None:
        self.cfg = ModelConfig(project_root=root_dir)
        self.segmenter = MultiDigitSegmenter()
        self.model_service = ModelService(self.cfg)

        self._init_full_canvas_state()
        self._ensure_local_model_loaded()

        if "ml_target_size" in st.session_state:
            self.cfg.target_image_size = st.session_state.ml_target_size
            self.model_service.config.target_image_size = st.session_state.ml_target_size
            self.model_service.preprocessor.target_size = st.session_state.ml_target_size

    def _init_full_canvas_state(self) -> None:
        """
        Initialize session keys specific to the full-canvas flow.
        """
        defaults = {
            "full_canvas_key": 0,
            "full_canvas_brush_size": 18,
            "full_canvas_last_prediction": "",
            "full_canvas_last_segment_count": 0,
            "full_canvas_last_debug_notes": [],
        }

        for key, value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value

    def _ensure_local_model_loaded(self) -> None:
        """
        Ensure a local model/scaler exist and align the effective target size.
        """
        has_model = "ml_model" in st.session_state
        has_scaler = "ml_scaler" in st.session_state

        if not (has_model and has_scaler):
            try:
                scaler = joblib.load(self.cfg.current_scaler_path)
                model = joblib.load(self.cfg.current_model_path)

                st.session_state.ml_scaler = scaler
                st.session_state.ml_model = model
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load local model/scaler.\n"
                    f"Model path: {self.cfg.current_model_path}\n"
                    f"Scaler path: {self.cfg.current_scaler_path}\n"
                    f"Original error: {exc}"
                ) from exc

        expected_features = getattr(st.session_state.ml_scaler, "n_features_in_", None)
        if expected_features:
            st.session_state.ml_target_size = int(math.sqrt(expected_features))

    def _get_canvas_dimensions(self, expected_text: str) -> tuple[int, int]:
        """
        Return a wider canvas for multi-digit answers.

        The visible canvas size is a UX choice.
        The recognizer still resizes each segment to the model target size later.
        """
        n = max(1, len(expected_text.strip()))

        # Base width for short answers, widen gradually for longer ones.
        width = 360 + max(0, n - 1) * 110
        width = min(width, 900)

        height = 280
        return width, height

    def _rerender_fresh_canvas(self) -> None:
        """
        Force a fresh canvas widget without resetting brush size.
        """
        st.session_state.full_canvas_key += 1
        st.rerun()

    def _render_debug_panel(self, expected_text: str) -> None:
        """
        Optional debug panel for full-canvas segmentation flow.
        """
        st.markdown("### debug window")
        c1, c2 = st.columns(2)
        c1.info(f"expected text: {expected_text}")
        c2.success(
            f"last prediction: {st.session_state.get('full_canvas_last_prediction', '--')}"
        )

        st.warning(
            f"last segment count: {st.session_state.get('full_canvas_last_segment_count', 0)}"
        )

        notes = st.session_state.get("full_canvas_last_debug_notes", [])
        if notes:
            for note in notes:
                st.caption(note)

        st.markdown("---")

    def _predict_sequence(self, pil_image) -> tuple[str, int, list[str]]:
        """
        Segment the full image and predict each segment left-to-right.

        Returns:
            (predicted_sequence, segment_count, debug_notes)
        """
        segmentation = self.segmenter.segment(pil_image)
        segments = segmentation.segments

        if not segments:
            return "", 0, segmentation.debug_notes

        labels: list[str] = []
        for seg in segments:
            result = self.model_service.predict_from_pil(seg.image)
            labels.append(str(result.predicted_label))

        predicted_sequence = "".join(labels)
        return predicted_sequence, len(segments), segmentation.debug_notes

    def render_input_panel(self) -> None:
        """
        Render the full-canvas input flow.
        """
        if not st.session_state.get("started", False):
            return

        current_qid = st.session_state.question_id
        expected_text = st.session_state.get("expected_answer_text", "")

        if st.session_state.get("debug_mode_enabled", False):
            self._render_debug_panel(expected_text)

        st.write("write the full answer on one canvas:")

        canvas_width, canvas_height = self._get_canvas_dimensions(expected_text)

        canvas = HandwritingCanvasComponent(
            project_root=root_dir,
            key_prefix="full_canvas",
            general_audio_mode=st.session_state.get("general_audio_mode", "file_first"),
            stroke_audio_mode=st.session_state.get("stroke_audio_mode", "web_synth"),
        )

        result = canvas.render(
            question_id=current_qid,
            canvas_version=st.session_state.full_canvas_key,
            width=canvas_width,
            height=canvas_height,
            default_stroke_width=18,
            submit_label="submit full answer",
            clear_label="clear",
            show_debug_banner=st.session_state.get("debug_mode_enabled", False),
        )

        if result.cleared:
            st.session_state.full_canvas_last_prediction = ""
            st.session_state.full_canvas_last_segment_count = 0
            st.session_state.full_canvas_last_debug_notes = ["canvas cleared by user."]
            self._rerender_fresh_canvas()
            return

        if result.submitted or result.auto_triggered:
            if not result.has_drawing:
                st.session_state.feedback = "no drawing detected."
                st.session_state.full_canvas_last_prediction = ""
                st.session_state.full_canvas_last_segment_count = 0
                st.session_state.full_canvas_last_debug_notes = ["no visible drawing found."]
                self._rerender_fresh_canvas()
                return

            try:
                predicted_text, segment_count, debug_notes = self._predict_sequence(
                    result.pil_image
                )

                st.session_state.full_canvas_last_prediction = predicted_text
                st.session_state.full_canvas_last_segment_count = segment_count
                st.session_state.full_canvas_last_debug_notes = debug_notes

                if predicted_text == "":
                    st.session_state.feedback = "could not segment a valid answer."
                    self._rerender_fresh_canvas()
                    return

                submit_answer_text(predicted_text, current_qid)
                self._rerender_fresh_canvas()
                return

            except Exception as exc:
                st.session_state.feedback = f"prediction error: {exc}"
                st.session_state.full_canvas_last_prediction = ""
                st.session_state.full_canvas_last_segment_count = 0
                st.session_state.full_canvas_last_debug_notes = [f"error: {exc}"]
                self._rerender_fresh_canvas()
                return


if __name__ == "__main__":
    app = BrainTrainFullCanvasApp()
    app.run()