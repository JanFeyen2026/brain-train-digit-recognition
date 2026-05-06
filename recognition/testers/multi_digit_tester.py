from __future__ import annotations

"""
Tkinter-based full-canvas multi-digit tester.

Run from project root:
    python -m recognition.testers.multi_digit_tester

This opens a LOCAL DESKTOP WINDOW, not Streamlit.
"""

import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from recognition.core.multi_digit_segmentation import MultiDigitSegmenter
from recognition.testers.base_tester import (
    BaseTesterApp,
    CANVAS_H_MULTI,
    CANVAS_W_MULTI,
)


class MultiDigitTesterApp(BaseTesterApp):
    """
    Local GUI app for full-canvas multi-digit recognition.
    """

    def __init__(self, root: tk.Tk):
        super().__init__(
            root,
            title="Multi-Digit Full-Canvas Tester",
            geometry="1280x760",
            canvas_width=CANVAS_W_MULTI,
            canvas_height=CANVAS_H_MULTI,
        )

        self.segmenter = MultiDigitSegmenter()

        self.result_text = tk.StringVar(value="Predicted sequence: --")
        self.parsed_value_text = tk.StringVar(value="Parsed value: --")
        self.segment_count_text = tk.StringVar(value="Detected segments: --")
        self.status_text = tk.StringVar(
            value="Draw a full multi-digit number, then click Predict Sequence."
        )

        self.segment_preview_images = []

        self._build_ui()

    def _build_ui(self) -> None:
        """
        Build the full tester UI.
        """
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main)
        left.pack(side="left", fill="both", expand=False)

        right = ttk.Frame(main)
        right.pack(side="left", fill="both", expand=True, padx=(18, 0))

        ttk.Label(
            left,
            text="Draw the full number at once",
            font=("Segoe UI", 16, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        self.build_canvas(left)

        controls = self.build_draw_controls(left)

        ttk.Button(
            controls,
            text="Predict Sequence",
            command=self.predict_sequence,
        ).grid(row=0, column=2, padx=8)

        ttk.Button(
            controls,
            text="Clear Canvas",
            command=self.clear_canvas,
        ).grid(row=0, column=3, padx=4)

        ttk.Label(
            right,
            text="Prediction output",
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")

        ttk.Label(
            right,
            textvariable=self.result_text,
            font=("Consolas", 18, "bold"),
            foreground="#1f4e79",
        ).pack(anchor="w", pady=(8, 4))

        ttk.Label(
            right,
            textvariable=self.parsed_value_text,
            font=("Segoe UI", 12),
        ).pack(anchor="w", pady=(0, 4))

        ttk.Label(
            right,
            textvariable=self.segment_count_text,
            font=("Segoe UI", 11),
        ).pack(anchor="w", pady=(0, 8))

        ttk.Label(
            right,
            textvariable=self.model_text,
            font=("Consolas", 8),
            wraplength=470,
            foreground="#666666",
        ).pack(anchor="w", pady=(0, 10))

        ttk.Label(
            right,
            textvariable=self.status_text,
            wraplength=470,
            foreground="#2a6f2a",
        ).pack(anchor="w", pady=(4, 12))

        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=10)

        ttk.Label(
            right,
            text="Detected segment previews",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        self.preview_frame = ttk.Frame(right)
        self.preview_frame.pack(anchor="w", fill="both", expand=True)

        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=10)

        ttk.Label(
            right,
            text=(
                "Version 1 assumptions:\n"
                "• positive integers only\n"
                "• reasonably separated digits\n"
                "• no decimals, negatives, or fractions yet"
            ),
            justify="left",
        ).pack(anchor="w")

    def clear_canvas(self) -> None:
        """
        Clear the drawing canvas and reset output panel.
        """
        self.reset_image()

        self.result_text.set("Predicted sequence: --")
        self.parsed_value_text.set("Parsed value: --")
        self.segment_count_text.set("Detected segments: --")
        self.status_text.set("Canvas cleared.")

        self._clear_preview_panel()

    def _clear_preview_panel(self) -> None:
        """
        Clear the segment preview panel.
        """
        for child in self.preview_frame.winfo_children():
            child.destroy()

        self.segment_preview_images = []

    def _render_segment_previews(
        self,
        segment_images: list[Image.Image],
        labels: list[str],
    ) -> None:
        """
        Render small preview cards for detected segments.
        """
        self._clear_preview_panel()

        if not segment_images:
            return

        for idx, (img, label) in enumerate(zip(segment_images, labels)):
            card = ttk.Frame(self.preview_frame, padding=6)
            card.grid(row=0, column=idx, padx=6, pady=6, sticky="n")

            thumb = img.convert("L").resize((56, 56))
            photo = ImageTk.PhotoImage(thumb)
            self.segment_preview_images.append(photo)

            ttk.Label(card, image=photo).pack()
            ttk.Label(card, text=f"#{idx + 1} → {label}").pack(pady=(4, 0))

    def predict_sequence(self) -> None:
        """
        Segment full canvas and predict each detected digit left-to-right.
        """
        try:
            segmentation = self.segmenter.segment(self.image)
        except Exception as exc:
            messagebox.showerror("Segmentation error", str(exc))
            return

        segments = segmentation.segments
        self.segment_count_text.set(f"Detected segments: {len(segments)}")

        if not segments:
            self.result_text.set("Predicted sequence: --")
            self.parsed_value_text.set("Parsed value: --")
            self.status_text.set("No digit segments were detected.")
            self._clear_preview_panel()
            return

        predicted_labels: list[str] = []
        segment_images: list[Image.Image] = []

        try:
            for seg in segments:
                result = self.model_service.predict_from_pil(seg.image)
                predicted_labels.append(str(result.predicted_label))
                segment_images.append(seg.image)
        except Exception as exc:
            messagebox.showerror("Prediction error", str(exc))
            return

        predicted_sequence = "".join(predicted_labels)
        self.result_text.set(f"Predicted sequence: {predicted_sequence}")

        try:
            parsed_value = int(predicted_sequence)
            self.parsed_value_text.set(f"Parsed value: {parsed_value}")
        except ValueError:
            self.parsed_value_text.set("Parsed value: invalid integer sequence")

        self._render_segment_previews(segment_images, predicted_labels)

        notes = (
            " | ".join(segmentation.debug_notes)
            if segmentation.debug_notes
            else "No debug notes."
        )

        self.status_text.set(f"Segmentation complete. {notes}")


def main() -> None:
    """
    Launch the multi-digit tester.
    """
    root = tk.Tk()
    MultiDigitTesterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()