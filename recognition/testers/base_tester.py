from __future__ import annotations

"""
Shared base utilities for local Tkinter recognition testers.

This file supports:
- single_digit_tester.py
- multi_digit_tester.py

It handles:
- finding the project root
- making recognition imports work
- loading config
- patching paths after restructure
- creating the shared ModelService
- shared canvas draw/erase behavior
"""

import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageDraw


# ============================================================
# PROJECT PATH BOOTSTRAP
# ============================================================

def find_project_root(start: Path) -> Path:
    """
    Find Digit Project root by walking upward until recognition/ exists.
    """
    start = start.resolve()

    for parent in [start, *start.parents]:
        if (parent / "recognition").exists():
            return parent

    raise RuntimeError(
        "Could not find project root. Expected a parent folder containing recognition/."
    )


PROJECT_ROOT = find_project_root(Path(__file__))

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from recognition.core.config import get_default_config
from recognition.core.model_service import ModelService


# ============================================================
# SHARED CONSTANTS
# ============================================================

CANVAS_W_SINGLE = 320
CANVAS_H_SINGLE = 320

CANVAS_W_MULTI = 720
CANVAS_H_MULTI = 280

BRUSH_SIZE = 18
ERASER_SIZE = 28

BG_COLOR = "white"
FG_COLOR = "black"


# ============================================================
# CONFIG PATCHING
# ============================================================

def safe_setattr(obj, name: str, value) -> None:
    """
    Safely set an attribute on config-like objects.
    """
    try:
        setattr(obj, name, value)
    except Exception:
        try:
            object.__setattr__(obj, name, value)
        except Exception:
            pass


def patch_config_paths_for_restructure(cfg, project_root: Path):
    """
    Patch config paths after moving ML files into recognition/.

    New structure:

        Digit Project/
        ├── recognition/
        │   ├── model_artifacts/
        │   └── data/
        ├── reports/
        ├── training/
        └── game/
    """
    project_root = project_root.resolve()
    recognition_root = project_root / "recognition"

    artifact_dir = recognition_root / "model_artifacts"
    data_dir = recognition_root / "data"
    reports_dir = project_root / "reports"

    safe_setattr(cfg, "project_root", project_root)
    safe_setattr(cfg, "recognition_root", recognition_root)

    safe_setattr(cfg, "artifact_dir", artifact_dir)
    safe_setattr(cfg, "model_artifacts_dir", artifact_dir)

    safe_setattr(cfg, "data_dir", data_dir)
    safe_setattr(cfg, "reports_dir", reports_dir)
    safe_setattr(cfg, "report_dir", reports_dir)

    # Current promoted artifacts.
    safe_setattr(cfg, "current_model_path", artifact_dir / "current" / "model.joblib")
    safe_setattr(cfg, "current_scaler_path", artifact_dir / "current" / "scaler.joblib")
    safe_setattr(cfg, "current_metadata_path", artifact_dir / "current" / "metadata.json")

    # Best promoted artifacts.
    safe_setattr(cfg, "best_model_path", artifact_dir / "best" / "model.joblib")
    safe_setattr(cfg, "best_scaler_path", artifact_dir / "best" / "scaler.joblib")
    safe_setattr(cfg, "best_metadata_path", artifact_dir / "best" / "metadata.json")

    # Old compatibility files.
    safe_setattr(cfg, "legacy_model_path", artifact_dir / "digit_logistic_model.joblib")
    safe_setattr(cfg, "legacy_scaler_path", artifact_dir / "digit_scaler.joblib")

    # Feedback files.
    safe_setattr(cfg, "custom_feedback_path", data_dir / "classification_feedback.csv")
    safe_setattr(cfg, "game_feedback_path", data_dir / "game_feedback.csv")

    # Make sure folders exist.
    artifact_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    return cfg


# ============================================================
# BASE TESTER CLASS
# ============================================================

class BaseTesterApp:
    """
    Shared parent class for local Tkinter tester windows.
    """

    def __init__(
        self,
        root: tk.Tk,
        *,
        title: str,
        geometry: str,
        canvas_width: int,
        canvas_height: int,
    ):
        self.root = root
        self.root.title(title)
        self.root.geometry(geometry)

        self.project_root = PROJECT_ROOT

        self.cfg = get_default_config(self.project_root)
        self.cfg = patch_config_paths_for_restructure(self.cfg, self.project_root)

        self.model_service = ModelService(self.cfg)

        self.canvas_width = canvas_width
        self.canvas_height = canvas_height

        self.mode = tk.StringVar(value="draw")
        self.model_text = tk.StringVar(value=self.model_summary())

        self.last_x = None
        self.last_y = None

        self.image = Image.new("RGB", (canvas_width, canvas_height), BG_COLOR)
        self.draw = ImageDraw.Draw(self.image)

        self.canvas: tk.Canvas | None = None

    def model_summary(self) -> str:
        """
        Return current model/scaler paths for display.
        """
        return (
            f"Model: {self.cfg.current_model_path}\n"
            f"Scaler: {self.cfg.current_scaler_path}"
        )

    def build_canvas(self, parent) -> tk.Canvas:
        """
        Create and bind the shared drawing canvas.
        """
        self.canvas = tk.Canvas(
            parent,
            width=self.canvas_width,
            height=self.canvas_height,
            bg=BG_COLOR,
            highlightthickness=1,
            highlightbackground="#999999",
        )
        self.canvas.pack()

        self.canvas.bind("<Button-1>", self.start_stroke)
        self.canvas.bind("<B1-Motion>", self.draw_stroke)
        self.canvas.bind("<ButtonRelease-1>", self.end_stroke)

        return self.canvas

    def build_draw_controls(self, parent) -> ttk.Frame:
        """
        Create shared draw/erase controls.
        """
        controls = ttk.Frame(parent)
        controls.pack(fill="x", pady=(10, 0))

        ttk.Radiobutton(
            controls,
            text="Draw",
            variable=self.mode,
            value="draw",
        ).grid(row=0, column=0, padx=4)

        ttk.Radiobutton(
            controls,
            text="Erase",
            variable=self.mode,
            value="erase",
        ).grid(row=0, column=1, padx=4)

        return controls

    def start_stroke(self, event) -> None:
        """
        Start a new mouse stroke.
        """
        self.last_x = event.x
        self.last_y = event.y

    def draw_stroke(self, event) -> None:
        """
        Draw or erase along the mouse path.
        """
        if self.canvas is None:
            return

        if self.last_x is None or self.last_y is None:
            self.last_x = event.x
            self.last_y = event.y
            return

        color = FG_COLOR if self.mode.get() == "draw" else BG_COLOR
        width = BRUSH_SIZE if self.mode.get() == "draw" else ERASER_SIZE

        self.canvas.create_line(
            self.last_x,
            self.last_y,
            event.x,
            event.y,
            fill=color,
            width=width,
            capstyle=tk.ROUND,
            smooth=True,
        )

        self.draw.line(
            [(self.last_x, self.last_y), (event.x, event.y)],
            fill=color,
            width=width,
        )

        self.last_x = event.x
        self.last_y = event.y

    def end_stroke(self, event) -> None:
        """
        End the active mouse stroke.
        """
        self.last_x = None
        self.last_y = None

    def reset_image(self) -> None:
        """
        Clear the visible canvas and reset the backing PIL image.
        """
        if self.canvas is not None:
            self.canvas.delete("all")

        self.image = Image.new(
            "RGB",
            (self.canvas_width, self.canvas_height),
            BG_COLOR,
        )
        self.draw = ImageDraw.Draw(self.image)