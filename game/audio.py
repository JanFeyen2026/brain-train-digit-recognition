from __future__ import annotations

import base64
import html
import math
import mimetypes
import struct
import wave
from pathlib import Path

import streamlit as st


class AudioManager:
    """
    Shared game-audio helper.

    Supports multiple audio file formats for custom assets:
    .wav, .mp3, .m4a, .aac, .ogg, .flac, .webm

    Fallback/generated Python sounds are still saved as .wav.
    """

    VALID_GENERAL_AUDIO_MODES = {
        "file_first",
        "python_synth_only",
        "file_only",
    }

    VALID_STROKE_AUDIO_MODES = {
        "web_synth",
        "file_first",
        "python_synth_only",
        "file_only",
    }

    SUPPORTED_AUDIO_EXTENSIONS = [
        ".wav",
        ".mp3",
        ".m4a",
        ".aac",
        ".ogg",
        ".flac",
        ".webm",
    ]

    def __init__(
        self,
        project_root: str | Path,
        general_audio_mode: str = "file_first",
        stroke_audio_mode: str = "web_synth",
    ):
        self.project_root = Path(project_root)
        self.audio_dir = self.project_root / "assets" / "audio"
        self.audio_dir.mkdir(parents=True, exist_ok=True)

        if general_audio_mode not in self.VALID_GENERAL_AUDIO_MODES:
            general_audio_mode = "file_first"

        if stroke_audio_mode not in self.VALID_STROKE_AUDIO_MODES:
            stroke_audio_mode = "web_synth"

        self.general_audio_mode = general_audio_mode
        self.stroke_audio_mode = stroke_audio_mode

        # These are base names now.
        # The resolver will accept background_loop.wav, background_loop.mp3, etc.
        self.background_name = "background_loop"
        self.correct_name = "correct"
        self.wrong_name = "wrong"
        self.game_over_name = "game_over"
        self.click_name = "click"

        self.stroke_down_name = "stroke_down"
        self.stroke_move_name = "stroke_move"
        self.stroke_up_name = "stroke_up"

    # -------------------------------------------------
    # MODE HELPERS
    # -------------------------------------------------
    def uses_web_synth_for_strokes(self) -> bool:
        return self.stroke_audio_mode == "web_synth"

    # -------------------------------------------------
    # PUBLIC RESOLVERS: GENERAL GAME AUDIO
    # -------------------------------------------------
    def resolve_background_music(self) -> Path | None:
        return self._resolve_audio_asset(
            base_name=self.background_name,
            generator=self._generate_background_loop,
            mode=self.general_audio_mode,
            fail_message="Could not resolve background music",
        )

    def resolve_correct_sfx(self) -> Path | None:
        return self._resolve_audio_asset(
            base_name=self.correct_name,
            generator=self._generate_correct_sfx,
            mode=self.general_audio_mode,
            fail_message="Could not resolve correct sound",
        )

    def resolve_wrong_sfx(self) -> Path | None:
        return self._resolve_audio_asset(
            base_name=self.wrong_name,
            generator=self._generate_wrong_sfx,
            mode=self.general_audio_mode,
            fail_message="Could not resolve wrong sound",
        )

    def resolve_game_over_sfx(self) -> Path | None:
        return self._resolve_audio_asset(
            base_name=self.game_over_name,
            generator=self._generate_game_over_sfx,
            mode=self.general_audio_mode,
            fail_message="Could not resolve game-over sound",
        )

    def resolve_click_sfx(self) -> Path | None:
        return self._resolve_audio_asset(
            base_name=self.click_name,
            generator=self._generate_click_sfx,
            mode=self.general_audio_mode,
            fail_message="Could not resolve click sound",
        )

    # -------------------------------------------------
    # PUBLIC RESOLVERS: STROKE AUDIO
    # -------------------------------------------------
    def resolve_stroke_down_sfx(self) -> Path | None:
        if self.uses_web_synth_for_strokes():
            return None

        return self._resolve_audio_asset(
            base_name=self.stroke_down_name,
            generator=self._generate_stroke_down_sfx,
            mode=self.stroke_audio_mode,
            fail_message="Could not resolve stroke-down sound",
        )

    def resolve_stroke_move_sfx(self) -> Path | None:
        if self.uses_web_synth_for_strokes():
            return None

        return self._resolve_audio_asset(
            base_name=self.stroke_move_name,
            generator=self._generate_stroke_move_sfx,
            mode=self.stroke_audio_mode,
            fail_message="Could not resolve stroke-move sound",
        )

    def resolve_stroke_up_sfx(self) -> Path | None:
        if self.uses_web_synth_for_strokes():
            return None

        return self._resolve_audio_asset(
            base_name=self.stroke_up_name,
            generator=self._generate_stroke_up_sfx,
            mode=self.stroke_audio_mode,
            fail_message="Could not resolve stroke-up sound",
        )

    # -------------------------------------------------
    # STREAMLIT RENDER HELPERS
    # -------------------------------------------------
    def render_looping_background_audio(
        self,
        volume: float = 0.35,
        autoplay: bool = True,
    ) -> None:
        path = self.resolve_background_music()
        if path is None:
            return

        html_str = self._build_audio_html(
            path=path,
            autoplay=autoplay,
            loop=True,
            hidden=True,
            element_id="bg-music",
            volume=volume,
        )
        st.components.v1.html(html_str, height=0)

    def render_one_shot_audio(
        self,
        sound_type: str,
        autoplay: bool = True,
        volume: float = 0.70,
    ) -> None:
        resolver_map = {
            "correct": self.resolve_correct_sfx,
            "wrong": self.resolve_wrong_sfx,
            "game_over": self.resolve_game_over_sfx,
            "stroke_down": self.resolve_stroke_down_sfx,
            "stroke_move": self.resolve_stroke_move_sfx,
            "stroke_up": self.resolve_stroke_up_sfx,
            "click": self.resolve_click_sfx,
        }

        resolver = resolver_map.get(sound_type)
        if resolver is None:
            self._warn(f"Unknown sound_type: {sound_type}")
            return

        path = resolver()
        if path is None:
            return

        html_str = self._build_audio_html(
            path=path,
            autoplay=autoplay,
            loop=False,
            hidden=True,
            element_id=f"sfx-{sound_type}",
            volume=volume,
        )
        st.components.v1.html(html_str, height=0)

    # -------------------------------------------------
    # CORE RESOLUTION LOGIC
    # -------------------------------------------------
    def _resolve_audio_asset(
        self,
        base_name: str,
        generator,
        mode: str,
        fail_message: str,
    ) -> Path | None:
        """
        Resolution order:

        file_only:
            use any supported file format if present

        file_first:
            use any supported file format if present;
            otherwise generate fallback .wav

        python_synth_only:
            always generate fallback .wav
        """
        try:
            generated_wav_path = self.audio_dir / f"{base_name}.wav"

            if mode == "file_only":
                return self._find_existing_audio_asset(base_name)

            if mode == "file_first":
                existing_path = self._find_existing_audio_asset(base_name)
                if existing_path is not None:
                    return existing_path

                generator(generated_wav_path)
                return generated_wav_path if generated_wav_path.exists() else None

            if mode == "python_synth_only":
                generator(generated_wav_path)
                return generated_wav_path if generated_wav_path.exists() else None

        except Exception as exc:
            self._warn(f"{fail_message}: {exc}")
            return None

        return None

    def _find_existing_audio_asset(self, base_name: str) -> Path | None:
        """
        Finds an audio file by base name across supported extensions.

        Example:
            base_name = "background_loop"

        Accepts:
            background_loop.wav
            background_loop.mp3
            background_loop.m4a
            background_loop.ogg
            etc.
        """
        for ext in self.SUPPORTED_AUDIO_EXTENSIONS:
            candidate = self.audio_dir / f"{base_name}{ext}"
            if candidate.exists() and candidate.is_file():
                return candidate

        return None

    # -------------------------------------------------
    # LOW-LEVEL HTML / ENCODING
    # -------------------------------------------------
    def _build_audio_html(
        self,
        path: Path,
        autoplay: bool,
        loop: bool,
        hidden: bool,
        element_id: str,
        volume: float,
    ) -> str:
        mime = self._guess_mime_type(path)
        data_b64 = base64.b64encode(path.read_bytes()).decode("utf-8")

        autoplay_attr = "autoplay" if autoplay else ""
        loop_attr = "loop" if loop else ""
        style_attr = "display:none;" if hidden else ""
        safe_id = html.escape(element_id, quote=True)
        volume = max(0.0, min(1.0, float(volume)))

        script = f"""
        <script>
        (function() {{
            const el = document.getElementById("{safe_id}");
            if (!el) return;

            const applyVolume = () => {{
                try {{
                    el.volume = {volume:.4f};
                }} catch (e) {{}}
            }};

            applyVolume();
            el.addEventListener("loadedmetadata", applyVolume);
            el.addEventListener("canplay", applyVolume);

            if ({str(autoplay).lower()}) {{
                const p = el.play();
                if (p && typeof p.catch === "function") {{
                    p.catch(() => {{}});
                }}
            }}
        }})();
        </script>
        """

        return f"""
        <audio id="{safe_id}" {autoplay_attr} {loop_attr} style="{style_attr}">
            <source src="data:{mime};base64,{data_b64}" type="{mime}">
        </audio>
        {script}
        """

    def _guess_mime_type(self, path: Path) -> str:
        ext = path.suffix.lower()

        mime_map = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".m4a": "audio/mp4",
            ".aac": "audio/aac",
            ".ogg": "audio/ogg",
            ".flac": "audio/flac",
            ".webm": "audio/webm",
        }

        if ext in mime_map:
            return mime_map[ext]

        guessed_mime, _ = mimetypes.guess_type(str(path))
        return guessed_mime or "audio/wav"

    # -------------------------------------------------
    # FALLBACK AUDIO GENERATION: GENERAL GAME AUDIO
    # -------------------------------------------------
    def _generate_correct_sfx(self, output_path: Path) -> None:
        tones = [
            (880.0, 0.10, 0.35),
            (1174.66, 0.12, 0.35),
        ]
        self._write_tone_sequence(output_path, tones)

    def _generate_wrong_sfx(self, output_path: Path) -> None:
        tones = [
            (440.0, 0.12, 0.35),
            (349.23, 0.18, 0.35),
        ]
        self._write_tone_sequence(output_path, tones)

    def _generate_game_over_sfx(self, output_path: Path) -> None:
        tones = [
            (659.25, 0.10, 0.30),
            (523.25, 0.12, 0.30),
            (392.00, 0.22, 0.30),
        ]
        self._write_tone_sequence(output_path, tones)

    def _generate_click_sfx(self, output_path: Path) -> None:
        tones = [
            (1200.0, 0.02, 0.30),
        ]
        self._write_tone_sequence(output_path, tones, pause_between=0.0)

    def _generate_background_loop(self, output_path: Path) -> None:
        tones = [
            (261.63, 0.20, 0.10),
            (329.63, 0.20, 0.10),
            (392.00, 0.20, 0.10),
            (329.63, 0.20, 0.10),
            (293.66, 0.20, 0.10),
            (349.23, 0.20, 0.10),
            (392.00, 0.20, 0.10),
            (349.23, 0.20, 0.10),
        ]
        self._write_tone_sequence(output_path, tones, pause_between=0.03)

    # -------------------------------------------------
    # FALLBACK AUDIO GENERATION: STROKE AUDIO
    # -------------------------------------------------
    def _generate_stroke_down_sfx(self, output_path: Path) -> None:
        tones = [
            (520.0, 0.025, 0.22),
            (420.0, 0.035, 0.18),
        ]
        self._write_tone_sequence(output_path, tones, pause_between=0.0)

    def _generate_stroke_move_sfx(self, output_path: Path) -> None:
        tones = [
            (700.0, 0.018, 0.08),
            (620.0, 0.018, 0.07),
            (560.0, 0.018, 0.06),
            (610.0, 0.018, 0.06),
            (540.0, 0.018, 0.05),
        ]
        self._write_tone_sequence(output_path, tones, pause_between=0.0)

    def _generate_stroke_up_sfx(self, output_path: Path) -> None:
        tones = [
            (430.0, 0.020, 0.16),
            (580.0, 0.028, 0.12),
        ]
        self._write_tone_sequence(output_path, tones, pause_between=0.0)

    # -------------------------------------------------
    # LOW-LEVEL WAVE GENERATION
    # -------------------------------------------------
    def _write_tone_sequence(
        self,
        output_path: Path,
        tones: list[tuple[float, float, float]],
        sample_rate: int = 44100,
        pause_between: float = 0.02,
    ) -> None:
        frames = bytearray()

        for freq, duration, volume in tones:
            frames.extend(
                self._make_sine_wave_bytes(
                    frequency=freq,
                    duration=duration,
                    volume=volume,
                    sample_rate=sample_rate,
                )
            )

            if pause_between > 0:
                frames.extend(
                    self._make_silence_bytes(
                        duration=pause_between,
                        sample_rate=sample_rate,
                    )
                )

        self._write_wav_bytes(output_path, bytes(frames), sample_rate)

    def _make_sine_wave_bytes(
        self,
        frequency: float,
        duration: float,
        volume: float,
        sample_rate: int,
    ) -> bytes:
        frame_count = int(sample_rate * duration)
        max_amp = int(32767 * max(0.0, min(volume, 1.0)))

        data = bytearray()

        for i in range(frame_count):
            t = i / sample_rate
            sample = int(max_amp * math.sin(2 * math.pi * frequency * t))
            data.extend(struct.pack("<h", sample))

        return bytes(data)

    def _make_silence_bytes(
        self,
        duration: float,
        sample_rate: int,
    ) -> bytes:
        frame_count = int(sample_rate * duration)
        return b"\x00\x00" * frame_count

    def _write_wav_bytes(
        self,
        output_path: Path,
        pcm_bytes: bytes,
        sample_rate: int,
    ) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)

    # -------------------------------------------------
    # SAFE WARNING HELPER
    # -------------------------------------------------
    def _warn(self, message: str) -> None:
        try:
            st.warning(message)
        except Exception:
            pass