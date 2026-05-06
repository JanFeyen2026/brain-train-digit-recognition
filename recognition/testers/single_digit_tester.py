from __future__ import annotations

"""
Tkinter-based tester for single-digit handwritten recognition.

Run from project root:
    python -m recognition.testers.single_digit_tester

This opens a LOCAL DESKTOP WINDOW, not Streamlit.
"""

import tkinter as tk
from tkinter import messagebox, ttk

from recognition.core.feedback import (
    ClassificationFeedbackRecord,
    ClassificationFeedbackRepository,
)
from recognition.testers.base_tester import (
    BaseTesterApp,
    CANVAS_H_SINGLE,
    CANVAS_W_SINGLE,
)


class SingleDigitTesterApp(BaseTesterApp):
    """
    Local GUI app for testing one handwritten digit at a time.
    """

    def __init__(self, root: tk.Tk):
        super().__init__(
            root,
            title="Single-Digit Recognition Tester",
            geometry="900x650",
            canvas_width=CANVAS_W_SINGLE,
            canvas_height=CANVAS_H_SINGLE,
        )

        self.feedback_repo = ClassificationFeedbackRepository(
            self.cfg.custom_feedback_path
        )

        self.result_text = tk.StringVar(value="Prediction: --")
        self.conf_text = tk.StringVar(value="Confidence: --")
        self.feedback_text = tk.StringVar(value="No feedback saved yet.")
        self.true_label_var = tk.StringVar(value="")
        self.stats_text = tk.StringVar(
            value="Saved samples: 0 | Correct: 0 | Wrong: 0"
        )

        self.last_prediction = None
        self.saved_total = 0
        self.saved_correct = 0
        self.saved_wrong = 0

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
            text="Draw a single digit",
            font=("Segoe UI", 16, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        self.build_canvas(left)

        controls = self.build_draw_controls(left)

        ttk.Button(
            controls,
            text="Predict",
            command=self.predict,
        ).grid(row=0, column=2, padx=8)

        ttk.Button(
            controls,
            text="Clear",
            command=self.clear_canvas,
        ).grid(row=0, column=3, padx=4)

        ttk.Label(
            right,
            text="Model output",
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")

        ttk.Label(
            right,
            textvariable=self.result_text,
            font=("Segoe UI", 16),
        ).pack(anchor="w", pady=(8, 2))

        ttk.Label(
            right,
            textvariable=self.conf_text,
            font=("Segoe UI", 12),
        ).pack(anchor="w", pady=(0, 8))

        ttk.Label(
            right,
            textvariable=self.model_text,
            font=("Consolas", 8),
            wraplength=430,
            foreground="#666666",
        ).pack(anchor="w", pady=(0, 10))

        ttk.Label(
            right,
            textvariable=self.stats_text,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 10))

        ttk.Label(
            right,
            text="Top probabilities (0–9)",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", pady=(10, 4))

        self.prob_labels = []
        for digit in range(10):
            lbl = ttk.Label(right, text=f"{digit}: --")
            lbl.pack(anchor="w")
            self.prob_labels.append(lbl)

        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=14)

        ttk.Label(
            right,
            text="Save feedback for future retraining",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        button_row = ttk.Frame(right)
        button_row.pack(anchor="w", fill="x", pady=(0, 8))

        ttk.Button(
            button_row,
            text="Correct",
            command=self.mark_correct,
        ).pack(side="left", padx=(0, 8))

        ttk.Button(
            button_row,
            text="Wrong",
            command=self.mark_wrong,
        ).pack(side="left")

        feedback_row = ttk.Frame(right)
        feedback_row.pack(anchor="w", fill="x")

        ttk.Label(feedback_row, text="True digit:").pack(side="left")

        self.true_label_entry = ttk.Entry(
            feedback_row,
            textvariable=self.true_label_var,
            width=8,
        )
        self.true_label_entry.pack(side="left", padx=(6, 8))

        ttk.Button(
            feedback_row,
            text="Save Wrong Label",
            command=self.save_wrong_label,
        ).pack(side="left")

        ttk.Label(
            right,
            textvariable=self.feedback_text,
            wraplength=380,
            foreground="#2a6f2a",
        ).pack(anchor="w", pady=(10, 0))

    def update_stats(self) -> None:
        """
        Refresh saved-feedback counters.
        """
        self.stats_text.set(
            f"Saved samples: {self.saved_total} | "
            f"Correct: {self.saved_correct} | Wrong: {self.saved_wrong}"
        )

    def clear_canvas(self) -> None:
        """
        Clear the drawing canvas and reset prediction display.
        """
        self.reset_image()

        self.result_text.set("Prediction: --")
        self.conf_text.set("Confidence: --")
        self.true_label_var.set("")
        self.last_prediction = None

        for digit in range(10):
            self.prob_labels[digit].config(text=f"{digit}: --")

    def predict(self) -> None:
        """
        Run prediction on the current canvas image.
        """
        try:
            result = self.model_service.predict_from_pil(self.image)
        except Exception as exc:
            messagebox.showerror("Prediction error", str(exc))
            return

        self.last_prediction = result

        self.result_text.set(f"Prediction: {result.predicted_label}")

        confidence = getattr(result, "confidence", None)
        if confidence is None:
            self.conf_text.set("Confidence: unavailable")
        else:
            self.conf_text.set(f"Confidence: {float(confidence):.4f}")

        probabilities = getattr(result, "probabilities", None)

        if probabilities is None:
            for digit in range(10):
                self.prob_labels[digit].config(text=f"{digit}: --")
            return

        for digit in range(10):
            if digit < len(probabilities):
                self.prob_labels[digit].config(
                    text=f"{digit}: {float(probabilities[digit]):.4f}"
                )
            else:
                self.prob_labels[digit].config(text=f"{digit}: --")

    def mark_correct(self) -> None:
        """
        Save most recent prediction as confirmed correct.
        """
        if self.last_prediction is None:
            messagebox.showinfo("Nothing to save", "Make a prediction first.")
            return

        flat = self.last_prediction.preprocess_result.array_flat.reshape(-1).tolist()

        record = ClassificationFeedbackRecord(
            true_label=str(self.last_prediction.predicted_label),
            predicted_label=str(self.last_prediction.predicted_label),
            processed_features=flat,
        )
        self.feedback_repo.append(record)

        self.saved_total += 1
        self.saved_correct += 1
        self.update_stats()

        self.feedback_text.set(
            f"Saved CORRECT sample with label={self.last_prediction.predicted_label}"
        )

    def mark_wrong(self) -> None:
        """
        Prompt user to enter the true digit.
        """
        if self.last_prediction is None:
            messagebox.showinfo("No prediction", "Make a prediction first.")
            return

        self.feedback_text.set(
            f"Model guessed {self.last_prediction.predicted_label}. "
            "Enter the true digit, then click Save Wrong Label."
        )
        self.true_label_entry.focus_set()

    def save_wrong_label(self) -> None:
        """
        Save most recent prediction as wrong with user-provided true digit.
        """
        if self.last_prediction is None:
            messagebox.showinfo("Nothing to save", "Make a prediction first.")
            return

        raw = self.true_label_var.get().strip()

        if raw == "":
            messagebox.showwarning("Missing label", "Enter the true digit first.")
            return

        if not raw.isdigit() or len(raw) != 1:
            messagebox.showwarning("Invalid label", "Enter a single digit 0-9.")
            return

        flat = self.last_prediction.preprocess_result.array_flat.reshape(-1).tolist()

        record = ClassificationFeedbackRecord(
            true_label=raw,
            predicted_label=str(self.last_prediction.predicted_label),
            processed_features=flat,
        )
        self.feedback_repo.append(record)

        self.saved_total += 1
        self.saved_wrong += 1
        self.update_stats()

        self.feedback_text.set(
            f"Saved WRONG sample: true={raw}, "
            f"predicted={self.last_prediction.predicted_label}"
        )
        self.true_label_var.set("")


def main() -> None:
    """
    Launch the single-digit tester.
    """
    root = tk.Tk()
    SingleDigitTesterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()