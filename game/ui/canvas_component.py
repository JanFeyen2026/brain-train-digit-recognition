from __future__ import annotations

"""
Reusable handwriting canvas component for Brain Train.

This component owns:
- rendering the drawable canvas
- converting canvas pixel data into a PIL image
- detecting whether visible drawing exists
- exposing submit / clear / auto-trigger results
- injecting browser-side canvas hook HTML when available

This file should stay UI-focused. It should not perform ML prediction.
"""

from dataclasses import dataclass
from pathlib import Path

import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from game.audio import AudioManager


@dataclass
class CanvasComponentResult:
    """
    Result returned after rendering and reading the canvas widget.
    """
    pil_image: Image.Image | None
    has_drawing: bool
    submitted: bool
    cleared: bool
    auto_triggered: bool


class HandwritingCanvasComponent:
    """
    Shared canvas UI component for handwriting-based input modes.
    """

    def __init__(
        self,
        project_root: str | Path,
        key_prefix: str = "handwriting_canvas",
        general_audio_mode: str = "file_first",
        stroke_audio_mode: str = "web_synth",
    ) -> None:
        self.project_root = Path(project_root)
        self.key_prefix = key_prefix
        self.audio = AudioManager(
            self.project_root,
            general_audio_mode=general_audio_mode,
            stroke_audio_mode=stroke_audio_mode,
        )

    def render(
        self,
        question_id: int,
        canvas_version: int = 0,
        width: int = 280,
        height: int = 280,
        default_stroke_width: int = 18,
        show_controls: bool = True,
        show_submit: bool = True,
        show_clear: bool = True,
        submit_label: str = "Submit Canvas Answer",
        clear_label: str = "Clear Canvas",
        enable_web_stroke_audio: bool = True,
        stroke_sfx_volume: float | None = None,
        show_debug_banner: bool = False,
    ) -> CanvasComponentResult:
        """
        Render the canvas UI and return the resulting interaction state.

        Brush-size behavior:
        - brush thickness is stored in one stable session key
        - the canvas widget still gets a changing key so it can refresh cleanly
        - this lets the user keep the same brush size across questions/submissions
        """
        submitted = False
        cleared = False
        auto_triggered = False

        if stroke_sfx_volume is None:
            stroke_sfx_volume = float(st.session_state.get("sfx_volume", 0.70))
        stroke_sfx_volume = max(0.0, min(1.0, stroke_sfx_volume))

        # Stable brush-size key for the whole stroke canvas experience.
        brush_size_key = f"{self.key_prefix}_brush_size"

        if brush_size_key not in st.session_state:
            st.session_state[brush_size_key] = default_stroke_width

        if show_controls:
            c1, c2 = st.columns([3, 1])
            with c2:
                stroke_width = st.slider(
                    "Brush size",
                    min_value=4,
                    max_value=24,
                    value=int(st.session_state[brush_size_key]),
                    step=1,
                    key=brush_size_key,
                )
        else:
            stroke_width = int(
                st.session_state.get(brush_size_key, default_stroke_width)
            )

        # Dynamic canvas key so the canvas itself refreshes when needed.
        canvas_key = f"{self.key_prefix}_qid_{question_id}_v{canvas_version}"

        audio_is_active = (
            enable_web_stroke_audio
            and self.audio.uses_web_synth_for_strokes()
        )

        self._inject_canvas_hooks(
            canvas_key=canvas_key,
            enable_audio=audio_is_active,
            volume=stroke_sfx_volume,
            show_debug_banner=show_debug_banner,
        )

        canvas_result = st_canvas(
            fill_color="rgba(0, 0, 0, 0)",
            stroke_width=stroke_width,
            stroke_color="#000000",
            background_color="#FFFFFF",
            width=width,
            height=height,
            drawing_mode="freedraw",
            key=canvas_key,
            update_streamlit=True,
        )

        pil_image = self._extract_pil_image(canvas_result)
        has_drawing = pil_image is not None and self._image_has_visible_content(pil_image)

        if show_submit or show_clear:
            submitted, cleared, auto_triggered = self._render_canvas_buttons(
                question_id=question_id,
                show_submit=show_submit,
                show_clear=show_clear,
                submit_label=submit_label,
                clear_label=clear_label,
            )

        return CanvasComponentResult(
            pil_image=pil_image,
            has_drawing=has_drawing,
            submitted=submitted,
            cleared=cleared,
            auto_triggered=auto_triggered,
        )

    def _extract_pil_image(self, canvas_result) -> Image.Image | None:
        """
        Convert raw canvas image data into a PIL RGB image when possible.
        """
        if canvas_result.image_data is None:
            return None

        try:
            return Image.fromarray(
                canvas_result.image_data.astype("uint8"),
                mode="RGBA",
            ).convert("RGB")
        except Exception:
            return None

    def _render_canvas_buttons(
        self,
        question_id: int,
        show_submit: bool,
        show_clear: bool,
        submit_label: str,
        clear_label: str,
    ) -> tuple[bool, bool, bool]:
        """
        Render submit/clear/hidden-auto-submit controls.

        Returns:
            Tuple of (submitted, cleared, auto_triggered).
        """
        submitted = False
        cleared = False
        auto_triggered = False

        cols = st.columns(3)

        if show_submit:
            with cols[0]:
                if st.button(
                    submit_label,
                    use_container_width=True,
                    key=f"{self.key_prefix}_submit_{question_id}",
                ):
                    submitted = True

        if show_clear:
            with cols[1]:
                if st.button(
                    clear_label,
                    use_container_width=True,
                    key=f"{self.key_prefix}_clear_{question_id}",
                ):
                    cleared = True

        with cols[2]:
            # Hidden button used as a bridge between browser-side auto-submit
            # hooks and Streamlit's widget model.
            st.markdown(
                """
                <style>
                div[data-testid="stButton"] button:has(div:contains("hidden_auto_submit")) {
                    display: none;
                }
                </style>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                "hidden_auto_submit",
                key=f"{self.key_prefix}_auto_{question_id}",
            ):
                auto_triggered = True

        return submitted, cleared, auto_triggered

    def render_stroke_sound_test_controls(self, volume: float | None = None) -> None:
        """
        Render manual test controls for stroke sound effects.
        """
        if volume is None:
            volume = float(st.session_state.get("sfx_volume", 0.70))
        volume = max(0.0, min(1.0, volume))

        st.markdown("#### Stroke sound test")
        c1, c2, c3 = st.columns(3)

        with c1:
            if st.button("Play Stroke Down", use_container_width=True):
                self.audio.render_one_shot_audio("stroke_down", volume=volume)
        with c2:
            if st.button("Play Stroke Move", use_container_width=True):
                self.audio.render_one_shot_audio("stroke_move", volume=volume)
        with c3:
            if st.button("Play Stroke Up", use_container_width=True):
                self.audio.render_one_shot_audio("stroke_up", volume=volume)

    def _image_has_visible_content(self, img: Image.Image) -> bool:
        """
        Return True when the canvas image contains visible non-white content.
        """
        gray = img.convert("L")
        extrema = gray.getextrema()
        if extrema is None:
            return False

        min_val, _ = extrema
        return min_val < 250

    def _inject_canvas_hooks(
        self,
        canvas_key: str,
        enable_audio: bool,
        volume: float,
        show_debug_banner: bool,
    ) -> None:
        """
        Inject the browser-side canvas hook HTML, if present.

        This is intentionally isolated here because the underlying DOM/iframe
        logic is a fragile browser integration detail.
        """
        base_gain = max(0.0, min(1.0, volume)) * 0.06

        hook_path = Path(__file__).resolve().parent / "canvas_hooks.html"
        if not hook_path.exists():
            return

        with open(hook_path, "r", encoding="utf-8") as f:
            template = f.read()

        js = template.replace("__CANVAS_KEY__", canvas_key)
        js = js.replace("__ENABLE_AUDIO__", "true" if enable_audio else "false")
        js = js.replace("__BASE_GAIN__", f"{base_gain:.6f}")

        if not show_debug_banner:
            js = js.replace(
                '<div id="js-debug-panel"',
                '<div id="js-debug-panel" style="display: none;"',
            )

        iframe_height = 45 if show_debug_banner else 0
        st.components.v1.html(js, height=iframe_height)