from __future__ import annotations

"""
Mixed-feedback trainer for combining a primary dataset with user feedback data.

This module owns the workflow for:
- loading the primary dataset
- loading custom handwritten feedback examples
- resizing bundles when native image sizes differ
- mixing train data from both sources
- evaluating on primary validation data
- optionally evaluating on feedback validation data
- archiving/saving the resulting artifacts and reports
"""

from abc import abstractmethod
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score

from recognition.core.config import ModelConfig
from recognition.core.feature_resizer import FeatureResizer
from recognition.core.reporting import TrainingReport
from recognition.datasets.base import DatasetBundle
from recognition.datasets.custom_feedback import CustomFeedbackAdapter
from training.base_trainer import BaseTrainer, TrainArtifacts


class BaseMixedFeedbackTrainer(BaseTrainer):
    """
    Base trainer for mixed training runs that combine:
    - a primary benchmark dataset
    - custom user feedback examples
    """

    def __init__(
        self,
        config: ModelConfig,
        feedback_csv: str | Path | None = None,
    ) -> None:
        super().__init__(config)

        if feedback_csv is None:
            self.feedback_csv = self.config.custom_feedback_path
        else:
            self.feedback_csv = Path(feedback_csv)

        self.feedback_adapter = CustomFeedbackAdapter(
            csv_path=self.feedback_csv,
            target_image_size=self.config.target_image_size,
        )
        self.resizer = FeatureResizer()

    @property
    @abstractmethod
    def trainer_name(self) -> str:
        """Human-readable trainer name."""
        raise NotImplementedError

    @abstractmethod
    def load_primary_bundle(self) -> DatasetBundle:
        """Load the main dataset used as the baseline training source."""
        raise NotImplementedError

    def load_feedback_bundle(self) -> DatasetBundle:
        """Load the custom feedback dataset."""
        return self.feedback_adapter.load()

    def prepare_bundle_features(
        self,
        bundle: DatasetBundle,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        Prepare bundle features for training.

        If the dataset's native image size differs from the configured target
        size, resize its flattened feature matrix before use.
        """
        notes: list[str] = []
        target_size = (self.config.target_image_size, self.config.target_image_size)

        if bundle.native_image_size == target_size:
            return bundle.X, bundle.y, notes

        resize_result = self.resizer.resize_flattened_dataset(
            X=bundle.X,
            source_size=bundle.native_image_size,
            target_size=target_size,
            warn_on_shrink=True,
        )

        notes.append(
            f"{bundle.name} resized from {bundle.native_image_size} "
            f"to {target_size} before training."
        )

        if resize_result.warning_issued:
            notes.append(
                f"{bundle.name} resizing may have caused information loss."
            )

        return resize_result.X_resized, bundle.y, notes

    def validate_feedback_bundle(
        self,
        feedback_bundle: DatasetBundle,
        X_feedback: np.ndarray,
        y_feedback: np.ndarray,
    ) -> list[str]:
        """
        Validate custom feedback before mixing it into training.

        This prevents accidentally mixing 8x8 feedback into a 28x28 run,
        or advanced-symbol feedback into a basic digit-only run.
        """
        notes: list[str] = []

        notes.append("Feedback compatibility validation started.")
        notes.append(f"Feedback CSV path: {self.feedback_csv}")
        notes.append(f"Feedback bundle name: {feedback_bundle.name}")
        notes.append(f"Feedback native image size: {feedback_bundle.native_image_size}")
        notes.append(
            f"Configured target image size: "
            f"{self.config.target_image_size}x{self.config.target_image_size}"
        )

        notes.extend(
            self.validate_training_arrays(
                X=X_feedback,
                y=y_feedback,
                source_name="feedback",
            )
        )

        notes.append("Feedback compatibility validation passed.")
        return notes

    def train(self) -> TrainArtifacts:
        """
        Run the mixed-feedback training workflow.
        """
        primary_bundle = self.load_primary_bundle()
        feedback_bundle = self.load_feedback_bundle()

        # Keep bundle label metadata aligned with the active config.
        primary_bundle.class_labels = self.config.class_labels
        feedback_bundle.class_labels = self.config.class_labels

        X_primary, y_primary, primary_notes = self.prepare_bundle_features(primary_bundle)
        X_feedback, y_feedback, feedback_notes = self.prepare_bundle_features(feedback_bundle)

        primary_validation_notes = self.validate_training_arrays(
            X=X_primary,
            y=y_primary,
            source_name="primary dataset",
        )

        feedback_validation_notes = self.validate_feedback_bundle(
            feedback_bundle=feedback_bundle,
            X_feedback=X_feedback,
            y_feedback=y_feedback,
        )
        X_primary_train, X_primary_val, y_primary_train, y_primary_val = self.split_data(
            X_primary,
            y_primary,
        )

        # If the feedback set is very small, use it all for training instead of
        # creating a tiny and unstable validation split.
        if len(X_feedback) >= 20 and len(np.unique(y_feedback)) > 1:
            X_feedback_train, X_feedback_val, y_feedback_train, y_feedback_val = self.split_data(
                X_feedback,
                y_feedback,
            )
            feedback_val_count = len(X_feedback_val)
        else:
            X_feedback_train, y_feedback_train = X_feedback, y_feedback
            X_feedback_val, y_feedback_val = None, None
            feedback_val_count = 0

        X_train_mix = np.vstack([X_primary_train, X_feedback_train])
        y_train_mix = np.concatenate([y_primary_train, y_feedback_train])

        scaler = self.fit_scaler(X_train_mix)
        X_train_mix_scaled = scaler.transform(X_train_mix)
        X_primary_val_scaled = scaler.transform(X_primary_val)

        if X_feedback_val is not None:
            X_feedback_val_scaled = scaler.transform(X_feedback_val)
        else:
            X_feedback_val_scaled = None

        model = self.build_model()
        model.fit(X_train_mix_scaled, y_train_mix)

        # Evaluate on the primary validation split.
        y_primary_pred = model.predict(X_primary_val_scaled)
        primary_acc = accuracy_score(y_primary_val, y_primary_pred)
        primary_status = self.config.readiness_label(primary_acc)

        # Optionally evaluate on held-out feedback validation data.
        if X_feedback_val_scaled is not None:
            y_feedback_pred = model.predict(X_feedback_val_scaled)
            feedback_acc = accuracy_score(y_feedback_val, y_feedback_pred)
            feedback_status = self.config.readiness_label(
                feedback_acc,
                min_thresh=self.config.min_custom_threshold,
                target_thresh=self.config.target_custom_threshold,
            )
        else:
            feedback_acc = None
            feedback_status = None

        # Archive previous current artifacts, then save this run as current.
        archive_result = self.repository.replace_current_with_archive(model, scaler)

        report = TrainingReport(
            dataset_name=f"{primary_bundle.name}+feedback",
            target_image_size=self.config.target_image_size,
            n_features=self.config.n_features,
            n_train_samples=len(X_train_mix),
            n_val_samples=len(X_primary_val),
            n_custom_train_samples=len(X_feedback_train),
            n_custom_val_samples=feedback_val_count,
            baseline_accuracy=primary_acc,
            baseline_status=primary_status,
            baseline_target=self.config.target_validation_threshold,
            custom_accuracy=feedback_acc,
            custom_status=feedback_status,
            custom_target=self.config.target_custom_threshold,
            custom_min_threshold=self.config.min_custom_threshold,
            current_model_path=str(self.config.current_model_path),
            current_scaler_path=str(self.config.current_scaler_path),
            archived_model_path=(
                str(archive_result.archived_model_path) if archive_result else None
            ),
            archived_scaler_path=(
                str(archive_result.archived_scaler_path) if archive_result else None
            ),
            archived_run_number=archive_result.run_number if archive_result else None,
            class_labels=self.config.class_labels,
        )

        report.add_note(f"trainer: {self.trainer_name}")
        report.add_note(
            f"primary dataset native image size: {primary_bundle.native_image_size}"
        )
        report.add_note(
            f"feedback dataset native image size: {feedback_bundle.native_image_size}"
        )
        report.add_note(f"primary dataset samples: {primary_bundle.n_samples}")
        report.add_note(f"feedback dataset samples: {feedback_bundle.n_samples}")

        for note in (
            primary_notes
            + feedback_notes
            + primary_validation_notes
            + feedback_validation_notes
        ):
            report.add_note(note)

        if feedback_acc is None:
            report.add_note(
                "All feedback samples were used in training due to small dataset size."
            )

        report_path = self.save_report(report)

        print()
        print("===== MIXED FEEDBACK TRAINING COMPLETE =====")
        print(f"Trainer: {self.trainer_name}")
        print(f"Primary dataset: {primary_bundle.name}")
        print(f"Feedback dataset: {feedback_bundle.name}")
        print(f"Primary validation accuracy: {primary_acc:.4f}")
        print(f"Primary readiness status: {primary_status}")

        if feedback_acc is not None:
            print(f"Feedback validation accuracy: {feedback_acc:.4f}")
            print(f"Feedback readiness status: {feedback_status}")
        else:
            print("Feedback validation accuracy: --")
            print("Feedback readiness status: --")

        print(f"Current model path: {self.config.current_model_path}")
        print(f"Current scaler path: {self.config.current_scaler_path}")
        print(f"Report path: {report_path}")

        return TrainArtifacts(
            model=model,
            scaler=scaler,
            report=report,
            report_path=report_path,
        )


class AdapterMixedFeedbackTrainer(BaseMixedFeedbackTrainer):
    """
    Mixed-feedback trainer that uses an external dataset adapter for the
    primary dataset source.
    """

    def __init__(
        self,
        config: ModelConfig,
        primary_adapter,
        feedback_csv: str | Path | None = None,
    ) -> None:
        super().__init__(config=config, feedback_csv=feedback_csv)
        self.primary_adapter = primary_adapter

    @property
    def trainer_name(self) -> str:
        """Name derived from the primary adapter."""
        return f"{self.primary_adapter.name}_mixed_feedback_trainer"

    def load_primary_bundle(self) -> DatasetBundle:
        """Load the primary dataset through the provided adapter."""
        return self.primary_adapter.load()