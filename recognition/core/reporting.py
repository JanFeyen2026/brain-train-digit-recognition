from __future__ import annotations

"""
Training-report data model and reporting service.

This module owns:
- the structured TrainingReport dataclass
- conversion of reports to human-readable text
- saving reports to JSON and text files

The reporting service is intentionally thin. Most report content is assembled
elsewhere, and this module focuses on storing and formatting it cleanly.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from recognition.core.utils import get_timestamp_string


@dataclass
class TrainingReport:
    """
    Data container for training session results and metadata.
    """
    dataset_name: str
    target_image_size: int
    n_features: int
    n_train_samples: int
    n_val_samples: int
    n_custom_train_samples: int
    n_custom_val_samples: int
    baseline_accuracy: float | None
    baseline_status: str | None
    baseline_target: float
    custom_accuracy: float | None
    custom_status: str | None
    custom_target: float
    custom_min_threshold: float
    current_model_path: str
    current_scaler_path: str
    archived_model_path: str | None
    archived_scaler_path: str | None
    archived_run_number: int | None

    # -----------------------------
    # AUGMENTATION REPORTING FIELDS
    # -----------------------------
    augmentation_enabled: bool = False
    augmentation_mode: str | None = None
    augmentation_include_identity: bool | None = None
    augmentation_grid_size: int | None = None
    augmentation_random_samples_per_image: int | None = None
    augmentation_thickness_values: list[int] = field(default_factory=list)
    n_train_samples_before_augmentation: int | None = None
    n_train_samples_after_augmentation: int | None = None

    report_title: str = "HANDWRITING ENGINE TRAINING REPORT"
    timestamp: str = field(default_factory=get_timestamp_string)
    class_labels: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def add_note(self, note: str) -> None:
        """
        Append a note to the report.
        """
        self.notes.append(note)

    def to_text(self) -> str:
        """
        Build a human-readable text summary of the report.
        """
        lines = [
            f"===== {self.report_title} =====",
            f"Timestamp: {self.timestamp}",
            f"Symbols in Vocabulary: {', '.join(self.class_labels)}",
            f"Dataset name: {self.dataset_name}",
            f"Target image size: {self.target_image_size}x{self.target_image_size}",
            f"Feature count: {self.n_features}",
            "",
            "----- SUCCESS CRITERIA -----",
            f"Baseline Target: {self.baseline_target * 100:.2f}%",
            f"Custom Target: {self.custom_target * 100:.2f}%",
            f"Custom Minimum Floor: {self.custom_min_threshold * 100:.2f}%",
            "",
            "----- AUGMENTATION -----",
            f"Enabled: {'Yes' if self.augmentation_enabled else 'No'}",
        ]

        if self.augmentation_enabled:
            lines.extend(
                [
                    f"Mode: {self.augmentation_mode}",
                    f"Include Identity: {self.augmentation_include_identity}",
                    (
                        f"Full Grid Size: {self.augmentation_grid_size}"
                        if self.augmentation_grid_size is not None
                        else "Full Grid Size: --"
                    ),
                    (
                        f"Random Samples / Image: {self.augmentation_random_samples_per_image}"
                        if self.augmentation_random_samples_per_image is not None
                        else "Random Samples / Image: --"
                    ),
                    (
                        f"Thickness Values: {self.augmentation_thickness_values}"
                        if self.augmentation_thickness_values
                        else "Thickness Values: --"
                    ),
                    (
                        "Train Samples Before Augmentation: "
                        f"{self.n_train_samples_before_augmentation}"
                        if self.n_train_samples_before_augmentation is not None
                        else "Train Samples Before Augmentation: --"
                    ),
                    (
                        "Train Samples After Augmentation: "
                        f"{self.n_train_samples_after_augmentation}"
                        if self.n_train_samples_after_augmentation is not None
                        else "Train Samples After Augmentation: --"
                    ),
                ]
            )

        lines.extend(
            [
                "",
                "----- RESULTS -----",
                (
                    f"Baseline Accuracy: {self.baseline_accuracy * 100:.2f}%"
                    if self.baseline_accuracy is not None
                    else "Baseline Accuracy: --"
                ),
                (
                    f"Baseline Status: {self.baseline_status}"
                    if self.baseline_status is not None
                    else "Baseline Status: --"
                ),
                (
                    f"Custom Accuracy: {self.custom_accuracy * 100:.2f}%"
                    if self.custom_accuracy is not None
                    else "Custom Accuracy: --"
                ),
                (
                    f"Custom Status: {self.custom_status}"
                    if self.custom_status is not None
                    else "Custom Status: --"
                ),
                "",
                "----- ARTIFACTS -----",
                f"Current Model: {self.current_model_path}",
                f"Current Scaler: {self.current_scaler_path}",
                f"Archived Model: {self.archived_model_path if self.archived_model_path else '--'}",
                f"Archived Scaler: {self.archived_scaler_path if self.archived_scaler_path else '--'}",
                "",
                "----- NOTES -----",
            ]
        )

        if self.notes:
            for idx, note in enumerate(self.notes, 1):
                lines.append(f"{idx}. {note}")
        else:
            lines.append("--")

        return "\n".join(lines)

    def save_to_json(self, filepath: Path) -> None:
        """
        Save the report as structured JSON.
        """
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with filepath.open("w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=4)

    def save_to_text(self, filepath: Path) -> None:
        """
        Save the report as a human-readable text file.
        """
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with filepath.open("w", encoding="utf-8") as f:
            f.write(self.to_text())


class ReportingService:
    """
    Thin service layer for storing training reports.
    """

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root)

    def save_report(self, report: TrainingReport, filepath: Path) -> None:
        """
        Save the structured JSON report.
        """
        report.save_to_json(filepath)

    def save_text_report(self, report: TrainingReport, filepath: Path) -> None:
        """
        Save the human-readable text report.
        """
        report.save_to_text(filepath)