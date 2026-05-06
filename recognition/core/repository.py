from __future__ import annotations

"""
Model artifact repository for saving, loading, and archiving trained artifacts.

V1 artifact layout:
- model_artifacts/digit_logistic_model.joblib
- model_artifacts/digit_scaler.joblib
- model_artifacts/archive/digit_logistic_model_testrun_1.joblib
- model_artifacts/archive/digit_scaler_testrun_1.joblib

V2 artifact layout:
- model_artifacts/current/model.joblib
- model_artifacts/current/scaler.joblib
- model_artifacts/current/metadata.json

- model_artifacts/archive/run_001_baseline_mnist_28x28_basic_mlp/
    model.joblib
    scaler.joblib
    metadata.json

This repository keeps backward compatibility with the old V1 filenames while
moving the project toward the cleaner V2 run-folder artifact structure.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import shutil
from typing import Any

import joblib

from recognition.core.config import ModelConfig


@dataclass
class ArchiveResult:
    """
    Information about an archived model/scaler pair.

    Kept compatible with older reporting code that expects:
    - run_number
    - archived_model_path
    - archived_scaler_path
    """

    run_number: int
    archived_model_path: Path
    archived_scaler_path: Path
    archived_metadata_path: Path | None = None
    archived_run_dir: Path | None = None


class ModelRepository:
    """
    Repository for current, archived, and legacy model artifacts.
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        self.config.ensure_dirs()

    # ============================================================
    # PATH HELPERS
    # ============================================================

    def _is_standard_current_path(self) -> bool:
        """
        Return True if this config points at the normal V2 current artifact path.

        This matters because comparison scripts may temporarily override:
        - current_model_name
        - current_scaler_name

        In that case we should not also overwrite the legacy app-active files.
        """
        standard_model = self.config.artifact_dir / "current" / "model.joblib"
        standard_scaler = self.config.artifact_dir / "current" / "scaler.joblib"

        return (
            self.config.current_model_path == standard_model
            and self.config.current_scaler_path == standard_scaler
        )

    def _metadata_path_for_current_config(self) -> Path:
        """
        Return the metadata path associated with the current model path.

        Normal V2 current:
            model_artifacts/current/metadata.json

        Temporary comparison artifact:
            model_artifacts/compare_temp/<run>_model.metadata.json
        """
        if self._is_standard_current_path():
            return self.config.current_metadata_path

        return self.config.current_model_path.with_suffix(".metadata.json")

    def _legacy_paths_exist(self) -> bool:
        """
        Return True if old V1 active artifacts exist.
        """
        return (
            self.config.legacy_current_model_path.exists()
            and self.config.legacy_current_scaler_path.exists()
        )

    def _current_paths_exist(self) -> bool:
        """
        Return True if V2 active artifacts exist.
        """
        return (
            self.config.current_model_path.exists()
            and self.config.current_scaler_path.exists()
        )

    def _get_existing_current_pair(self) -> tuple[Path, Path, Path | None] | None:
        """
        Return the existing active model/scaler/metadata paths.

        Priority:
        1. V2 current path
        2. V1 legacy path
        """
        if self._current_paths_exist():
            metadata_path = self._metadata_path_for_current_config()
            return (
                self.config.current_model_path,
                self.config.current_scaler_path,
                metadata_path if metadata_path.exists() else None,
            )

        if self._legacy_paths_exist():
            return (
                self.config.legacy_current_model_path,
                self.config.legacy_current_scaler_path,
                None,
            )

        return None

    def _safe_name(self, value: str) -> str:
        """
        Convert a string into a safe file/folder name.
        """
        chars: list[str] = []

        for ch in str(value):
            if ch.isalnum() or ch in {"_", "-", "."}:
                chars.append(ch)
            else:
                chars.append("_")

        return "".join(chars)

    def _build_run_slug(self) -> str:
        """
        Build a descriptive run slug from config values.

        Example:
            baseline_mnist_28x28_basic_mlp
        """
        run_mode = getattr(self.config, "run_mode", "baseline")
        experiment_name = getattr(self.config, "experiment_name", "")

        if experiment_name:
            return self._safe_name(experiment_name)

        model_type = getattr(self.config, "model_type", "unknown_model")

        return self._safe_name(
            f"{run_mode}_"
            f"{self.config.dataset_name}_"
            f"{self.config.target_image_size}x{self.config.target_image_size}_"
            f"{self.config.vocab_mode}_"
            f"{model_type}"
        )

    # ============================================================
    # CURRENT CHECKS
    # ============================================================

    def current_model_exists(self) -> bool:
        """
        Return True if the active model exists.

        Checks V2 first, then legacy V1 fallback.
        """
        return (
            self.config.current_model_path.exists()
            or self.config.legacy_current_model_path.exists()
        )

    def current_scaler_exists(self) -> bool:
        """
        Return True if the active scaler exists.

        Checks V2 first, then legacy V1 fallback.
        """
        return (
            self.config.current_scaler_path.exists()
            or self.config.legacy_current_scaler_path.exists()
        )

    def has_current_artifacts(self) -> bool:
        """
        Return True if either V2 current artifacts or V1 legacy artifacts exist.
        """
        return self._get_existing_current_pair() is not None

    # ============================================================
    # CURRENT LOADING
    # ============================================================

    def load_current_model(self) -> Any:
        """
        Load the active model artifact.

        Priority:
        1. V2 current model
        2. V1 legacy model
        """
        existing = self._get_existing_current_pair()

        if existing is None:
            raise FileNotFoundError(
                "No current model artifacts found. Checked:\n"
                f"- {self.config.current_model_path}\n"
                f"- {self.config.legacy_current_model_path}"
            )

        model_path, _, _ = existing
        return joblib.load(model_path)

    def load_current_scaler(self) -> Any:
        """
        Load the active scaler artifact.

        Priority:
        1. V2 current scaler
        2. V1 legacy scaler
        """
        existing = self._get_existing_current_pair()

        if existing is None:
            raise FileNotFoundError(
                "No current scaler artifacts found. Checked:\n"
                f"- {self.config.current_scaler_path}\n"
                f"- {self.config.legacy_current_scaler_path}"
            )

        _, scaler_path, _ = existing
        return joblib.load(scaler_path)

    def load_current(self) -> tuple[Any, Any]:
        """
        Load and return the current model and scaler together.
        """
        return self.load_current_model(), self.load_current_scaler()

    def load_current_metadata(self) -> dict[str, Any] | None:
        """
        Load current metadata if it exists.

        Returns None if no metadata exists yet.
        """
        existing = self._get_existing_current_pair()

        if existing is None:
            return None

        _, _, metadata_path = existing

        if metadata_path is None or not metadata_path.exists():
            return None

        with metadata_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    # ============================================================
    # RUN NUMBERING
    # ============================================================

    def next_test_run_number(self) -> int:
        """
        Compute the next archive run number.

        New V2 format scans:
            archive/run_001_...
            archive/run_002_...

        Also tolerates old V1 files:
            digit_logistic_model_testrun_1.joblib
        """
        nums: list[int] = []

        # V2 archive folders.
        for path in self.config.archive_dir.glob("run_*"):
            if not path.is_dir():
                continue

            parts = path.name.split("_")
            if len(parts) < 2:
                continue

            try:
                nums.append(int(parts[1]))
            except ValueError:
                pass

        # V1 archive files.
        for path in self.config.archive_dir.glob("digit_logistic_model_testrun_*.joblib"):
            try:
                nums.append(int(path.stem.split("_")[-1]))
            except ValueError:
                pass

        return 1 if not nums else max(nums) + 1

    # ============================================================
    # METADATA
    # ============================================================

    def build_metadata(
        self,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Build metadata for the current config/run.

        Training code can pass extra values such as:
        - accuracy
        - readiness_status
        - report_path
        """
        payload: dict[str, Any] = {
            "dataset_name": self.config.dataset_name,
            "target_image_size": self.config.target_image_size,
            "n_features": self.config.n_features,
            "vocab_mode": self.config.vocab_mode,
            "class_labels": self.config.class_labels,
            "model_type": getattr(self.config, "model_type", "unknown_model"),
            "experiment_name": getattr(self.config, "experiment_name", None),
            "augmentation_enabled": self.config.augmentation.enabled,
            "augmentation_mode": (
                self.config.augmentation.mode
                if self.config.augmentation.enabled
                else None
            ),
            "current_model_path": str(self.config.current_model_path),
            "current_scaler_path": str(self.config.current_scaler_path),
        }

        if extra:
            payload.update(extra)

        return payload

    def save_metadata(
        self,
        metadata_path: Path,
        metadata: dict[str, Any],
    ) -> None:
        """
        Save metadata JSON.
        """
        metadata_path.parent.mkdir(parents=True, exist_ok=True)

        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)

    # ============================================================
    # ARCHIVING
    # ============================================================

    def archive_current(self) -> ArchiveResult | None:
        """
        Move the previous current artifacts into a V2 archive run folder.

        If no current artifacts exist, returns None.
        """
        existing = self._get_existing_current_pair()

        if existing is None:
            return None

        source_model_path, source_scaler_path, source_metadata_path = existing

        run_number = self.next_test_run_number()
        run_slug = self._build_run_slug()

        run_dir = self.config.archive_dir / f"run_{run_number:03d}_{run_slug}"
        run_dir.mkdir(parents=True, exist_ok=True)

        archived_model_path = run_dir / "model.joblib"
        archived_scaler_path = run_dir / "scaler.joblib"
        archived_metadata_path = run_dir / "metadata.json"

        shutil.move(str(source_model_path), str(archived_model_path))
        shutil.move(str(source_scaler_path), str(archived_scaler_path))

        if source_metadata_path is not None and source_metadata_path.exists():
            shutil.move(str(source_metadata_path), str(archived_metadata_path))
        else:
            metadata = self.build_metadata(
                {
                    "archived_from": "legacy_or_metadata_missing",
                    "archived_run_number": run_number,
                    "archived_run_dir": str(run_dir),
                }
            )
            self.save_metadata(archived_metadata_path, metadata)

        # Remove stale legacy copies if they still exist.
        # They will be recreated when a new normal current model is saved.
        for legacy_path in [
            self.config.legacy_current_model_path,
            self.config.legacy_current_scaler_path,
        ]:
            if legacy_path.exists():
                try:
                    legacy_path.unlink()
                except OSError:
                    pass

        return ArchiveResult(
            run_number=run_number,
            archived_model_path=archived_model_path,
            archived_scaler_path=archived_scaler_path,
            archived_metadata_path=archived_metadata_path,
            archived_run_dir=run_dir,
        )

    # ============================================================
    # SAVING
    # ============================================================

    def save_new_current(
        self,
        model: Any,
        scaler: Any,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        Save a new current model/scaler pair.

        Normal V2 current path:
            model_artifacts/current/model.joblib
            model_artifacts/current/scaler.joblib
            model_artifacts/current/metadata.json

        If this config points at temporary comparison paths, the model/scaler
        are saved there and legacy app-active files are NOT overwritten.
        """
        self.config.current_model_path.parent.mkdir(parents=True, exist_ok=True)
        self.config.current_scaler_path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(model, self.config.current_model_path)
        joblib.dump(scaler, self.config.current_scaler_path)

        metadata_payload = metadata if metadata is not None else self.build_metadata()
        metadata_path = self._metadata_path_for_current_config()
        self.save_metadata(metadata_path, metadata_payload)

        # Legacy compatibility:
        # Only copy to old V1 names when this is the real standard current path.
        # Do not do this for temp comparison artifacts.
        if self._is_standard_current_path():
            joblib.dump(model, self.config.legacy_current_model_path)
            joblib.dump(scaler, self.config.legacy_current_scaler_path)

    def replace_current_with_archive(
        self,
        model: Any,
        scaler: Any,
        metadata: dict[str, Any] | None = None,
    ) -> ArchiveResult | None:
        """
        Archive previous current artifacts, then save the new current artifacts.

        Returns:
            ArchiveResult if old artifacts were archived, otherwise None.
        """
        archive_result = self.archive_current()
        self.save_new_current(model, scaler, metadata=metadata)
        return archive_result