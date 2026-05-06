from __future__ import annotations

"""
Central configuration for the ML portion of the project.

This module owns:
- project-relative paths
- dataset/model artifact naming
- image size / feature size assumptions
- class-label vocabulary settings
- validation / readiness thresholds
- optional augmentation settings

V2 artifact layout:
- model_artifacts/current/model.joblib
- model_artifacts/current/scaler.joblib
- model_artifacts/current/metadata.json

- model_artifacts/best/model.joblib
- model_artifacts/best/scaler.joblib
- model_artifacts/best/metadata.json

- model_artifacts/archive/run_###_<conditions>/
    model.joblib
    scaler.joblib
    metadata.json

Backward compatibility:
Older V1 app paths used:
- model_artifacts/digit_logistic_model.joblib
- model_artifacts/digit_scaler.joblib

Those are kept as legacy paths so old code can still be supported while the
project moves to the current/ archive/ best/ structure.
"""

from dataclasses import dataclass, field
from pathlib import Path

from recognition.core.augmentation import AugmentationConfig


@dataclass
class ModelConfig:
    """
    Shared ML configuration object.

    This config is used by the app, testers, API, and training base code.

    Training-specific fields such as model_type should live in
    training/config.py as a child TrainingConfig.
    """

    project_root: Path

    # -----------------------------
    # DATASET / IMAGE CONFIG
    # -----------------------------
    dataset_name: str = "sklearn_digits"
    target_image_size: int = 8
    vocab_mode: str = "basic"

    # -----------------------------
    # VALIDATION / READINESS
    # -----------------------------
    min_validation_threshold: float = 0.90
    target_validation_threshold: float = 0.93

    min_custom_threshold: float = 0.85
    target_custom_threshold: float = 0.90

    # -----------------------------
    # V2 ACTIVE ARTIFACT NAMES
    # -----------------------------
    current_model_name: str = "current/model.joblib"
    current_scaler_name: str = "current/scaler.joblib"
    current_metadata_name: str = "current/metadata.json"

    # -----------------------------
    # V2 BEST ARTIFACT NAMES
    # -----------------------------
    best_model_name: str = "best/model.joblib"
    best_scaler_name: str = "best/scaler.joblib"
    best_metadata_name: str = "best/metadata.json"

    # -----------------------------
    # V1 LEGACY ARTIFACT NAMES
    # -----------------------------
    legacy_current_model_name: str = "digit_logistic_model.joblib"
    legacy_current_scaler_name: str = "digit_scaler.joblib"

    # -----------------------------
    # DATA FILE NAMES
    # -----------------------------
    custom_feedback_name: str = "custom_handwriting_feedback.csv"
    multi_feedback_name: str = "multi_digit_feedback.csv"

    keep_report_history: bool = True

    # -----------------------------
    # OPTIONAL AUGMENTATION SETTINGS
    # -----------------------------
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)

    # ============================================================
    # VOCABULARY
    # ============================================================

    @property
    def basic_chars(self) -> list[str]:
        """Return the digit-only vocabulary."""
        return [str(i) for i in range(10)]

    @property
    def advanced_chars(self) -> list[str]:
        """
        Return the expanded vocabulary used for future symbol support.

        Do not use this until real symbol training data exists.
        """
        return self.basic_chars + ["-", ".", "/"]

    @property
    def class_labels(self) -> list[str]:
        """
        Return the active class labels for the current vocabulary mode.
        """
        if self.vocab_mode == "advanced":
            return self.advanced_chars
        return self.basic_chars

    @property
    def n_features(self) -> int:
        """Return the flat feature count implied by the target image size."""
        return self.target_image_size * self.target_image_size

    # ============================================================
    # DIRECTORY PATHS
    # ============================================================

    # ============================================================
    # DIRECTORY PATHS
    # ============================================================

    @property
    def recognition_root(self) -> Path:
        """Root directory for the recognition package/system."""
        return self.project_root / "recognition"

    @property
    def artifact_dir(self) -> Path:
        """Root directory for model artifacts."""
        return self.recognition_root / "model_artifacts"

    @property
    def current_dir(self) -> Path:
        """Directory for the active app/tester model."""
        return self.artifact_dir / "current"

    @property
    def best_dir(self) -> Path:
        """Directory for the best selected model from comparison runs."""
        return self.artifact_dir / "best"

    @property
    def archive_dir(self) -> Path:
        """Directory for archived historical run folders."""
        return self.artifact_dir / "archive"

    @property
    def compare_temp_dir(self) -> Path:
        """Directory for temporary comparison-run artifacts."""
        return self.artifact_dir / "compare_temp"

    @property
    def data_dir(self) -> Path:
        """Directory that stores local data files such as feedback CSVs."""
        return self.recognition_root / "data"

    @property
    def reports_dir(self) -> Path:
        """Directory that stores training/report outputs."""
        return self.project_root / "reports"

    # ============================================================
    # CURRENT ACTIVE ARTIFACT PATHS
    # ============================================================

    @property
    def current_model_path(self) -> Path:
        """Path to the active trained model artifact."""
        return self.artifact_dir / self.current_model_name

    @property
    def current_scaler_path(self) -> Path:
        """Path to the active scaler artifact."""
        return self.artifact_dir / self.current_scaler_name

    @property
    def current_metadata_path(self) -> Path:
        """Path to metadata for the active model/scaler pair."""
        return self.artifact_dir / self.current_metadata_name

    # ============================================================
    # BEST ARTIFACT PATHS
    # ============================================================

    @property
    def best_model_path(self) -> Path:
        """Path to the best selected model artifact."""
        return self.artifact_dir / self.best_model_name

    @property
    def best_scaler_path(self) -> Path:
        """Path to the best selected scaler artifact."""
        return self.artifact_dir / self.best_scaler_name

    @property
    def best_metadata_path(self) -> Path:
        """Path to metadata for the best selected model/scaler pair."""
        return self.artifact_dir / self.best_metadata_name

    # ============================================================
    # LEGACY V1 PATHS
    # ============================================================

    @property
    def legacy_current_model_path(self) -> Path:
        """
        Old V1 active model path.

        Kept temporarily for backward compatibility.
        """
        return self.artifact_dir / self.legacy_current_model_name

    @property
    def legacy_current_scaler_path(self) -> Path:
        """
        Old V1 active scaler path.

        Kept temporarily for backward compatibility.
        """
        return self.artifact_dir / self.legacy_current_scaler_name

    # ============================================================
    # DATA PATHS
    # ============================================================

    @property
    def custom_feedback_path(self) -> Path:
        """Path to single-symbol handwritten feedback data."""
        return self.data_dir / self.custom_feedback_name

    @property
    def multi_feedback_path(self) -> Path:
        """Path to multi-symbol / sequence feedback data."""
        return self.data_dir / self.multi_feedback_name

    # ============================================================
    # SETUP HELPERS
    # ============================================================

    def ensure_dirs(self) -> None:
        """
        Ensure all expected project directories exist.
        """
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.current_dir.mkdir(parents=True, exist_ok=True)
        self.best_dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self.compare_temp_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # REPORTING HELPERS
    # ============================================================

    def readiness_label(
        self,
        acc: float,
        min_thresh: float | None = None,
        target_thresh: float | None = None,
    ) -> str:
        """
        Convert an accuracy score into a simple project-readiness label.

        This is a reporting/helper function only. It does not affect training.
        """
        if min_thresh is None:
            min_thresh = self.min_validation_threshold
        if target_thresh is None:
            target_thresh = self.target_validation_threshold

        if acc < 0.85:
            return "NOT READY"
        if acc < min_thresh:
            return "EARLY PROTOTYPE"
        if acc < target_thresh:
            return "READY TO CONTINUE"
        return "STRONG CONFIG"


def get_default_config(project_root: str | Path) -> ModelConfig:
    """
    Create a default config and ensure its expected directories exist.
    """
    cfg = ModelConfig(project_root=Path(project_root))
    cfg.ensure_dirs()
    return cfg