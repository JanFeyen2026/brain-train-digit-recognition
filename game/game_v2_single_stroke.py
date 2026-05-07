from __future__ import annotations

"""
Stroke-input version of the Brain Train game.

This app is responsible for:
- rendering the handwriting canvas UI
- loading the digit model/scaler for local fallback inference
- optionally attempting API inference first
- assembling recognized symbols into a buffer
- submitting the completed answer through the shared game engine
- capturing game-side single-stroke feedback for ML analysis

Current game-feedback capture scope:
- single-stroke questions only
- saves expected vs predicted
- saves processed features
- stores dataset/model context metadata
"""

import math
import sys
from pathlib import Path

import joblib
import numpy as np
import requests

# Needed for Streamlit Community Cloud deployment.
# When Streamlit runs a file inside game/, it may not automatically see
# the project root, so this adds the root folder to Python's import path.

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from recognition.core.config import ModelConfig
from recognition.core.game_feedback import (
    GameStrokeFeedbackRecord,
    GameStrokeFeedbackRepository,
)
from recognition.core.utils import preprocess_pil_image
from game.engine import submit_answer_value
from game.shared.base_game_app import BaseBrainTrainApp
from game.ui.canvas_component import HandwritingCanvasComponent

# Ensure the project root is importable when this file is run directly.
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))


class BrainTrainStrokeApp(BaseBrainTrainApp):
    """
    Concrete Brain Train app that accepts stroke-based handwritten input.
    """

    page_title = "brain train math game"
    intro_text = "draw a single digit to cast your answer."
    input_mode_name = "stroke"

    def __init__(self) -> None:
        """
        Initialize app configuration, session keys, ML artifacts,
        and game-feedback storage.
        """
        self.cfg = ModelConfig(project_root=root_dir)
        self._init_stroke_session_state()
        self._ensure_local_model_loaded()

        self.game_feedback_repo = GameStrokeFeedbackRepository(
            self.cfg.data_dir / "game_stroke_feedback.csv"
        )

        # Keep config aligned with saved scaler/model feature expectations.
        if "ml_target_size" in st.session_state:
            self.cfg.target_image_size = st.session_state.ml_target_size

    def _init_stroke_session_state(self) -> None:
        """
        Initialize session keys used specifically by the stroke-input flow.
        """
        defaults = {
            "stroke_canvas_key": 0,
            "stroke_canvas_brush_size": 18,
            "current_input_buffer": "",
            "last_action_debug": "waiting for input...",
            "pending_submission": None,
        }

        for key, value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value

    def _ensure_local_model_loaded(self) -> None:
        """
        Ensure a local model and scaler are available in session state.

        The stroke app tries API inference first, but local fallback inference
        is still required so the game can run even when the API server is not up.
        """
        has_model = "ml_model" in st.session_state
        has_scaler = "ml_scaler" in st.session_state

        if has_model and has_scaler:
            return

        try:
            scaler = joblib.load(self.cfg.current_scaler_path)
            model = joblib.load(self.cfg.current_model_path)

            st.session_state.ml_scaler = scaler
            st.session_state.ml_model = model

            expected_features = getattr(scaler, "n_features_in_", None)
            if expected_features:
                st.session_state.ml_target_size = int(math.sqrt(expected_features))
            else:
                st.session_state.ml_target_size = self.cfg.target_image_size

        except Exception as exc:
                raise RuntimeError(
                    f"Failed to load local model/scaler.\n"
                    f"Model path: {self.cfg.current_model_path}\n"
                    f"Scaler path: {self.cfg.current_scaler_path}\n"
                    f"Original error: {exc}"
                ) from exc

    def _render_debug_panel(self, expected_length: int) -> None:
        """
        Render an optional debug panel for stroke-mode state visibility.
        """
        st.markdown("### debug window")
        cols = st.columns(2)
        cols[0].info(f"expected digits: {expected_length}")
        cols[1].success(f"registered buffer: {st.session_state.current_input_buffer}")
        st.warning(f"last action: {st.session_state.last_action_debug}")
        st.markdown("---")

    def _submit_pending_answer_if_ready(self, current_qid: int) -> bool:
        """
        Submit any pending answer that was queued on the prior rerun.

        Returns:
            True if a submission was processed and the caller should stop.
            False otherwise.
        """
        if st.session_state.pending_submission is None:
            return False

        final_answer = st.session_state.pending_submission
        st.session_state.pending_submission = None
        submit_answer_value(final_answer, current_qid)
        st.rerun()
        return True

    def _predict_symbol_via_api(self, X: np.ndarray) -> tuple[str, float | None, str]:
        """
        Try API-based inference first.

        Returns:
            (predicted_symbol, confidence, inference_source)
        """
        server_url = "http://127.0.0.1:8000/predict"
        payload = {"pixels": X.flatten().tolist()}

        response = requests.post(server_url, json=payload, timeout=1.0)
        response.raise_for_status()
        api_result = response.json()

        prediction_str = str(api_result["predicted_digit"])
        confidence = api_result.get("confidence", None)

        st.session_state.last_action_debug = (
            f"image processed via API. number received: {prediction_str}"
        )
        return prediction_str, confidence, "api"

    def _predict_symbol_locally(self, X: np.ndarray) -> tuple[str, float | None, str]:
        """
        Run local fallback inference using the cached scaler/model.

        Returns:
            (predicted_symbol, confidence, inference_source)
        """
        X_scaled = st.session_state.ml_scaler.transform(X)
        probs = st.session_state.ml_model.predict_proba(X_scaled)[0]
        conf = float(np.max(probs))
        pred_index = int(np.argmax(probs))

        if conf > 0.70:
            prediction_str = self.cfg.class_labels[pred_index]
            st.session_state.last_action_debug = (
                "image processed locally (fallback). "
                f"high confidence. number received: {prediction_str}"
            )
            return prediction_str, conf, "local"

        st.session_state.last_action_debug = (
            "image processed locally (fallback). low confidence. symbol sent: ?"
        )
        return "?", conf, "local"

    def _predict_symbol(
        self,
        pil_image,
    ) -> tuple[str, float | None, np.ndarray, bool, str]:
        """
        Predict one symbol from the provided canvas image.

        Returns:
            (
                predicted_symbol,
                confidence,
                processed_features_2d_or_flat,
                was_blank,
                inference_source,
            )
        """
        X = preprocess_pil_image(pil_image, self.cfg.target_image_size)
        max_pixel_val = float(np.max(X))

        if max_pixel_val <= 0:
            st.session_state.last_action_debug = (
                "image processed. canvas was blank. blank sent over (O)."
            )
            return "O", None, X, True, "blank"

        try:
            prediction_str, confidence, source = self._predict_symbol_via_api(X)
            return prediction_str, confidence, X, False, source
        except Exception:
            prediction_str, confidence, source = self._predict_symbol_locally(X)
            return prediction_str, confidence, X, False, source

    def _save_game_feedback(
        self,
        expected_text: str,
        predicted_text: str,
        confidence: float | None,
        processed_features: np.ndarray,
        was_blank: bool,
        inference_source: str,
    ) -> None:
        """
        Save single-stroke game feedback for ML analysis.

        Current scope:
        - only records single-stroke questions
        - expected_text should be length 1 for meaningful capture
        """
        flat = processed_features.reshape(-1).tolist()
        is_correct = int(expected_text == predicted_text)

        record = GameStrokeFeedbackRecord(
            source_type="game_stroke_single",
            trained_dataset_name=self.cfg.dataset_name,
            vocab_mode=self.cfg.vocab_mode,
            target_image_size=self.cfg.target_image_size,
            expected_text=expected_text,
            predicted_text=predicted_text,
            is_correct=is_correct,
            confidence=confidence,
            was_blank=int(was_blank),
            inference_source=inference_source,
            processed_features=flat,
        )
        self.game_feedback_repo.append(record)

    def _queue_completed_buffer_if_ready(self, expected_length: int) -> None:
        """
        Queue a pending integer submission once the buffer is full.

        The buffer may contain placeholder "O" values for blanks. Those are
        stripped before final integer conversion.
        """
        buffer_length = len(st.session_state.current_input_buffer)
        if buffer_length < expected_length:
            return

        try:
            final_answer = int(st.session_state.current_input_buffer.replace("O", ""))
        except ValueError:
            final_answer = -1

        st.session_state.pending_submission = final_answer
        st.session_state.current_input_buffer = ""
        st.session_state.last_action_debug = (
            f"buffer full. pending submission: {final_answer}"
        )

    def _handle_symbol_result(self, prediction_str: str, expected_length: int) -> None:
        """
        Handle one recognized symbol and update the input buffer/state.
        """
        is_digit = prediction_str.isdigit()
        is_blank = prediction_str == "O"
        is_question = prediction_str == "?"

        if is_digit or is_blank or is_question:
            st.session_state.current_input_buffer += prediction_str
            self._queue_completed_buffer_if_ready(expected_length)
        else:
            st.session_state.feedback = (
                f"model saw {prediction_str}, which requires a digit."
            )

    def _handle_empty_trigger(self, expected_length: int) -> None:
        """
        Handle an auto/manual trigger with no visible drawing detected.
        """
        st.session_state.current_input_buffer += "O"
        st.session_state.last_action_debug = (
            "timer fired. no drawing detected. blank sent over (O)."
        )

        if len(st.session_state.current_input_buffer) >= expected_length:
            st.session_state.pending_submission = -1
            st.session_state.current_input_buffer = ""
            st.session_state.last_action_debug = (
                "buffer full with blanks. pending submission: -1"
            )

    def _rerender_fresh_canvas(self) -> None:
        """
        Increment the canvas version so Streamlit recreates the canvas itself,
        while leaving the brush-size session value untouched.
        """
        st.session_state.stroke_canvas_key += 1
        st.rerun()

    def _get_canvas_dimensions(self) -> tuple[int, int]:
        """
        Return UI canvas dimensions.

        The recognizer still resizes to target_image_size before inference.
        """
        return 280, 280

    def render_input_panel(self) -> None:
        """
        Render the stroke-based answer input panel.
        """
        if not st.session_state.get("started", False):
            return

        current_qid = st.session_state.question_id
        expected_length = st.session_state.get("expected_symbol_count", 1)
        expected_text = st.session_state.get("expected_answer_text", "")

        if self._submit_pending_answer_if_ready(current_qid):
            return

        if st.session_state.get("debug_mode_enabled", False):
            self._render_debug_panel(expected_length)

        st.write("draw your answer:")

        canvas_width, canvas_height = self._get_canvas_dimensions()

        canvas = HandwritingCanvasComponent(
            project_root=root_dir,
            key_prefix="stroke_canvas",
            general_audio_mode=st.session_state.get("general_audio_mode", "file_first"),
            stroke_audio_mode=st.session_state.get("stroke_audio_mode", "web_synth"),
        )

        result = canvas.render(
            question_id=current_qid,
            canvas_version=st.session_state.stroke_canvas_key,
            width=canvas_width,
            height=canvas_height,
            default_stroke_width=18,
            submit_label="manual submit",
            clear_label="clear",
            show_debug_banner=st.session_state.get("debug_mode_enabled", False),
        )

        if result.submitted:
            st.session_state.last_action_debug = "manual submit pressed."

        if result.auto_triggered or result.submitted:
            if result.has_drawing:
                try:
                    (
                        prediction_str,
                        confidence,
                        processed_features,
                        was_blank,
                        inference_source,
                    ) = self._predict_symbol(result.pil_image)

                    # Save game feedback only for simple single-stroke questions for now.
                    if len(expected_text) == 1:
                        self._save_game_feedback(
                            expected_text=expected_text,
                            predicted_text=prediction_str,
                            confidence=confidence,
                            processed_features=processed_features,
                            was_blank=was_blank,
                            inference_source=inference_source,
                        )

                    self._handle_symbol_result(prediction_str, expected_length)
                except Exception as exc:
                    st.session_state.feedback = f"prediction error: {exc}"
                    st.session_state.last_action_debug = f"error: {exc}"
            else:
                # If the trigger fires without visible drawing, treat it as blank
                # and still save feedback for single-stroke questions.
                if len(expected_text) == 1:
                    blank_features = np.zeros(
                        (1, self.cfg.target_image_size * self.cfg.target_image_size),
                        dtype=np.float32,
                    )
                    self._save_game_feedback(
                        expected_text=expected_text,
                        predicted_text="O",
                        confidence=None,
                        processed_features=blank_features,
                        was_blank=True,
                        inference_source="blank",
                    )

                self._handle_empty_trigger(expected_length)

            self._rerender_fresh_canvas()
            return

        if result.cleared:
            st.session_state.current_input_buffer = ""
            st.session_state.last_action_debug = "canvas cleared by user."
            self._rerender_fresh_canvas()


if __name__ == "__main__":
    app = BrainTrainStrokeApp()
    app.run()