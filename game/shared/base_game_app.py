from __future__ import annotations

"""
Shared base shell for Brain Train game apps.

This module owns the common app frame used by different input modes:
- page setup
- session-state initialization
- sidebar controls
- metrics
- start/restart controls
- timer display
- history display
- audio payload rendering

Concrete subclasses are responsible only for rendering the input panel.
"""

import base64
import json
import os
from abc import ABC, abstractmethod
from pathlib import Path

import streamlit as st

from game.audio import AudioManager
from game.engine import (
    end_rush_game,
    get_question_time_remaining,
    get_rush_time_remaining,
    next_question,
    process_timeout_and_advance,
    start_new_game,
)
from game.state import init_game_state


class BaseBrainTrainApp(ABC):
    """
    Base class for Brain Train app variants.

    Subclasses customize:
    - page_title
    - intro_text
    - input_mode_name
    - render_input_panel()
    """

    page_title: str = "brain train math game"
    intro_text: str = "choose an input mode."
    input_mode_name: str = "base"

    def run(self) -> None:
        """
        Run the shared app shell.

        The order here matters:
        1. configure page
        2. initialize session state
        3. initialize audio/session flags
        4. create shared services
        5. render common UI sections
        """
        self.configure_page()
        init_game_state()
        self._init_audio_state()

        self.project_root = Path(__file__).resolve().parent.parent.parent
        self.audio = AudioManager(
            project_root=self.project_root,
            general_audio_mode=st.session_state.general_audio_mode,
            stroke_audio_mode=st.session_state.stroke_audio_mode,
        )

        st.session_state.input_mode = self.input_mode_name

        self.render_sidebar()
        self.render_header()
        self.render_metrics()
        self.render_start_controls()
        self.render_rush_summary_if_needed()
        self.render_game_body()
        self.render_history()
        self.render_audio_layer()

    def configure_page(self) -> None:
        """Configure the Streamlit page."""
        st.set_page_config(
            page_title=self.page_title,
            page_icon="brain",
            layout="centered",
        )

    def render_header(self) -> None:
        """Render the app title and intro text."""
        st.title(self.page_title)
        st.write(self.intro_text)

    def render_sidebar(self) -> None:
        """
        Render the shared sidebar controls.

        This includes:
        - game settings
        - timing settings
        - audio settings
        - optional debug controls
        """
        st.sidebar.header("game settings")

        st.session_state.game_mode = st.sidebar.selectbox(
            "math type",
            ["Addition", "Subtraction", "Multiplication"],
            index=["Addition", "Subtraction", "Multiplication"].index(
                st.session_state.game_mode
            ),
        )

        st.session_state.difficulty = st.sidebar.selectbox(
            "difficulty",
            ["Easy", "Medium", "Hard"],
            index=["Easy", "Medium", "Hard"].index(
                st.session_state.difficulty
            ),
        )

        st.session_state.play_mode = st.sidebar.selectbox(
            "timer style",
            ["Question Timer", "Rush Mode"],
            index=["Question Timer", "Rush Mode"].index(
                st.session_state.play_mode
            ),
        )

        st.session_state.question_time_limit = st.sidebar.slider(
            "seconds per question",
            min_value=3,
            max_value=30,
            value=st.session_state.question_time_limit,
            step=1,
        )

        st.session_state.rush_time_limit = st.sidebar.slider(
            "rush mode total seconds",
            min_value=15,
            max_value=180,
            value=st.session_state.rush_time_limit,
            step=5,
        )

        st.sidebar.markdown("---")
        st.sidebar.subheader("audio")

        st.session_state.audio_enabled = st.sidebar.toggle(
            "enable audio",
            value=st.session_state.audio_enabled,
        )

        st.session_state.background_music_enabled = st.sidebar.toggle(
            "background music",
            value=st.session_state.background_music_enabled,
            disabled=not st.session_state.audio_enabled,
        )

        st.session_state.general_audio_mode = st.sidebar.selectbox(
            "general audio mode",
            ["file_first", "python_synth_only", "file_only"],
            index=["file_first", "python_synth_only", "file_only"].index(
                st.session_state.general_audio_mode
            ),
            disabled=not st.session_state.audio_enabled,
        )

        st.session_state.stroke_audio_mode = st.sidebar.selectbox(
            "stroke audio mode",
            ["web_synth", "file_first", "python_synth_only", "file_only"],
            index=["web_synth", "file_first", "python_synth_only", "file_only"].index(
                st.session_state.stroke_audio_mode
            ),
            disabled=not st.session_state.audio_enabled,
        )

        st.session_state.music_volume = st.sidebar.slider(
            "music volume",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.music_volume,
            step=0.05,
            disabled=not st.session_state.audio_enabled,
        )

        st.session_state.sfx_volume = st.sidebar.slider(
            "sfx volume",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.sfx_volume,
            step=0.05,
            disabled=not st.session_state.audio_enabled,
        )

        st.sidebar.markdown("---")
        st.session_state.debug_mode_enabled = st.sidebar.toggle(
            "enable debug mode",
            value=st.session_state.debug_mode_enabled,
        )

        if st.session_state.debug_mode_enabled:
            self._render_debug_audio_controls()

    def _render_debug_audio_controls(self) -> None:
        """
        Render optional debug controls for audio testing.

        This stays separate so render_sidebar() remains easier to scan.
        """
        st.sidebar.markdown("audio control")

        if st.sidebar.button(
            "unlock audio",
            use_container_width=True,
            disabled=not st.session_state.audio_enabled,
        ):
            st.session_state.audio_unlock_seq += 1
            self._mark_audio_event("click")

        c1, c2 = st.sidebar.columns(2)
        with c1:
            if st.button(
                "play music",
                use_container_width=True,
                disabled=not st.session_state.audio_enabled,
                key="sidebar_play_music_btn",
            ):
                st.session_state.background_music_enabled = True
                st.session_state.force_music_test = True
                st.session_state.music_command_seq += 1
                self._mark_audio_event("click")

        with c2:
            if st.button(
                "stop music",
                use_container_width=True,
                disabled=not st.session_state.audio_enabled,
                key="sidebar_stop_music_btn",
            ):
                st.session_state.background_music_enabled = False
                st.session_state.force_music_test = False
                st.session_state.music_command_seq += 1
                self._mark_audio_event("click")

        st.sidebar.markdown("audio test")

        c3, c4 = st.sidebar.columns(2)
        with c3:
            if st.button(
                "test correct",
                use_container_width=True,
                disabled=not st.session_state.audio_enabled,
                key="sidebar_test_correct_btn",
            ):
                self._mark_audio_event("correct")

        with c4:
            if st.button(
                "test wrong",
                use_container_width=True,
                disabled=not st.session_state.audio_enabled,
                key="sidebar_test_wrong_btn",
            ):
                self._mark_audio_event("wrong")

        c5, c6 = st.sidebar.columns(2)
        with c5:
            if st.button(
                "test game over",
                use_container_width=True,
                disabled=not st.session_state.audio_enabled,
                key="sidebar_test_game_over_btn",
            ):
                self._mark_audio_event("game_over")

        with c6:
            if st.button(
                "test stroke",
                use_container_width=True,
                disabled=not st.session_state.audio_enabled,
                key="sidebar_test_stroke_btn",
            ):
                self._mark_audio_event("stroke_move")

    def render_metrics(self) -> None:
        """Render the top-line game metrics."""
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("score", st.session_state.score)
        m2.metric("attempts", st.session_state.attempts)
        m3.metric("streak", st.session_state.streak)
        m4.metric("best streak", st.session_state.best_streak)

    def render_start_controls(self) -> None:
        """Render start/restart and skip controls."""
        if st.session_state.started:
            c1, c2 = st.columns(2)

            with c1:
                if st.button("start / restart game", use_container_width=True):
                    start_new_game()
                    self._mark_audio_event("click")

            with c2:
                if st.button("skip / next question", use_container_width=True):
                    next_question()
                    self._mark_audio_event("click")
        else:
            c1, c2, c3 = st.columns([1, 2, 1])

            with c2:
                if st.button("start / restart game", use_container_width=True):
                    start_new_game()
                    self._mark_audio_event("click")

    def render_rush_summary_if_needed(self) -> None:
        """Render the rush-mode game-over summary if rush mode has ended."""
        if st.session_state.rush_game_over:
            if not st.session_state.game_over_audio_played:
                self._mark_audio_event("game_over")
                st.session_state.game_over_audio_played = True

            st.warning("rush mode concluded.")
            st.info(
                f"final score: {st.session_state.score} correct out of "
                f"{st.session_state.attempts} attempts."
            )

    def render_game_body(self) -> None:
        """
        Render the main game content area.

        Subclasses provide the actual input panel implementation.
        """
        if not st.session_state.started:
            st.info("press start / restart game to begin.")
            return

        self.render_question_card()
        self.render_live_timers()
        self.render_input_panel()

        if st.session_state.feedback:
            st.success(st.session_state.feedback)

    def render_question_card(self) -> None:
        """Render the current question in a large central card."""
        st.markdown("solve this")
        st.markdown(
            f"""
            <div style="font-size: 3rem; font-weight: 700; text-align: center;
                        padding: 1rem; border-radius: 1rem; border: 1px solid #ddd;">
                {st.session_state.current_question} = ?
            </div>
            """,
            unsafe_allow_html=True,
        )

    def render_live_timers(self) -> None:
        """
        Render live timer output using a Streamlit fragment.

        The fragment reruns every second so the timer display stays live
        without forcing the rest of the page to fully rebuild.
        """
        @st.fragment(run_every="1s")
        def live_timers():
            if not st.session_state.started:
                return

            if st.session_state.play_mode == "Question Timer":
                remaining = get_question_time_remaining()
                st.write(f"question timer: {remaining} sec")

                if remaining <= 0:
                    process_timeout_and_advance()
                    st.rerun()
            else:
                rush_remaining = get_rush_time_remaining()
                st.write(f"rush timer: {rush_remaining} sec")

                if rush_remaining <= 0:
                    end_rush_game()
                    st.rerun()

        live_timers()

    def render_history(self) -> None:
        """Render a compact recent-attempt history."""
        st.subheader("recent attempts")

        if not st.session_state.history:
            st.write("no attempts yet.")
            return

        for item in st.session_state.history[:10]:
            st.write(
                f"{item['question']} = ? | "
                f"your answer: {item['your_answer']} | "
                f"correct: {item['correct_answer']} | "
                f"result: {item['result']} | "
                f"time: {item['time_sec']} s"
            )

    def _init_audio_state(self) -> None:
        """
        Initialize audio-related session keys.

        A few values can also be seeded from environment variables so local
        debugging is easier without editing code.
        """
        if "debug_mode_enabled" not in st.session_state:
            st.session_state.debug_mode_enabled = (
                os.environ.get("GAME_DEBUG_MODE", "False") == "True"
            )

        if "question_time_limit" not in st.session_state:
            st.session_state.question_time_limit = int(
                os.environ.get("GAME_QUESTION_TIME", 10)
            )

        if "rush_time_limit" not in st.session_state:
            st.session_state.rush_time_limit = int(
                os.environ.get("GAME_RUSH_TIME", 60)
            )

        defaults = {
            "audio_enabled": True,
            "background_music_enabled": True,
            "general_audio_mode": "file_first",
            "stroke_audio_mode": "web_synth",
            "music_volume": 0.35,
            "sfx_volume": 0.70,
            "last_audio_event": None,
            "last_audio_event_seq": 0,
            "game_over_audio_played": False,
            "force_music_test": False,
            "music_command_seq": 0,
            "audio_unlock_seq": 0,
            "is_game_over_silent": False,
        }

        for key, value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value

    def _mark_audio_event(self, event_name: str | None) -> None:
        """
        Mark a fresh audio event for the browser-side audio controller.

        The event sequence is incremented so repeated identical events are
        still treated as new.
        """
        st.session_state.last_audio_event = event_name
        st.session_state.last_audio_event_seq += 1

    def _audio_src_from_path(self, path: Path | None) -> str:
        """
        Convert a local audio file path into a base64 data URL for embedding.
        """
        if path is None or not path.exists():
            return ""

        suffix = path.suffix.lower()
        if suffix == ".mp3":
            mime = "audio/mpeg"
        elif suffix == ".ogg":
            mime = "audio/ogg"
        else:
            mime = "audio/wav"

        data_b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:{mime};base64,{data_b64}"

    def render_audio_layer(self) -> None:
        """
        Render the browser-side audio controller payload.

        Important:
        audio should be driven by explicit events already written into
        session state by the engine/UI. We are intentionally not inferring
        sound effects from feedback text here.
        """
        if not st.session_state.audio_enabled:
            return

        is_silent = st.session_state.get("is_game_over_silent", False)
        music_enabled = bool(st.session_state.background_music_enabled) and not is_silent

        payload = {
            "background": self._audio_src_from_path(self.audio.resolve_background_music()),
            "correct": self._audio_src_from_path(self.audio.resolve_correct_sfx()),
            "wrong": self._audio_src_from_path(self.audio.resolve_wrong_sfx()),
            "game_over": self._audio_src_from_path(self.audio.resolve_game_over_sfx()),
            "click": self._audio_src_from_path(self.audio.resolve_click_sfx()),
            "musicEnabled": music_enabled,
            "musicVolume": float(st.session_state.music_volume),
            "sfxVolume": float(st.session_state.sfx_volume),
            "autoplayRequest": bool(st.session_state.force_music_test),
            "eventName": st.session_state.last_audio_event or "",
            "eventSeq": int(st.session_state.last_audio_event_seq),
            "musicCmdSeq": int(st.session_state.music_command_seq),
            "unlockSeq": int(st.session_state.audio_unlock_seq),
        }

        payload_json = json.dumps(payload)

        hook_path = Path(__file__).resolve().parents[1] / "ui" / "audio_controller.html"
        if hook_path.exists():
            with open(hook_path, "r", encoding="utf-8") as f:
                template = f.read()
                js = template.replace("__AUDIO_PAYLOAD__", payload_json)
                st.components.v1.html(js, height=0)

        # Reset one-shot flags after rendering the current payload.
        st.session_state.force_music_test = False
        st.session_state.last_audio_event = None

    @abstractmethod
    def render_input_panel(self) -> None:
        """
        Render the app-specific input UI.

        Implemented by subclasses such as keyboard and handwriting modes.
        """
        raise NotImplementedError