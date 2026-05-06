from __future__ import annotations

"""
Base trainer for the ML pipeline.

This module owns the shared training workflow used by concrete trainers:
- load dataset bundle
- prepare features
- split train/validation data
- optionally augment training data only
- fit scaler
- train selected model
- evaluate validation accuracy
- archive current artifacts
- save current artifacts with metadata
- write reports
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from recognition.core.augmentation import DatasetAugmenter
from recognition.core.config import ModelConfig
from recognition.core.reporting import ReportingService, TrainingReport
from recognition.core.repository import ModelRepository
from recognition.datasets.base import DatasetBundle
from training.models.factory import build_model_from_config


@dataclass
class TrainArtifacts:
    """
    Structured output returned after a training run.
    """
    model: object
    scaler: StandardScaler
    report: TrainingReport
    report_path: Path


class BaseTrainer(ABC):
    """
    Shared trainer base class for dataset-specific trainers.
    """

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.repository = ModelRepository(config)
        self.reporting_service = ReportingService(config.project_root)
        self.config.ensure_dirs()

    @property
    @abstractmethod
    def trainer_name(self) -> str:
        """Human-readable name for this trainer."""
        raise NotImplementedError

    @abstractmethod
    def load_training_bundle(self) -> DatasetBundle:
        """Load the dataset bundle used by this trainer."""
        raise NotImplementedError

    def prepare_features(self, bundle: DatasetBundle) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the feature matrix and labels for training.
        """
        return bundle.X, bundle.y

    def expected_feature_count(self) -> int:
        """
        Return the number of flattened features expected by the active config.
        """
        return int(self.config.target_image_size) ** 2

    def validate_feature_matrix(
        self,
        X: np.ndarray,
        source_name: str,
    ) -> list[str]:
        """
        Validate that a feature matrix matches the configured target size.

        This is shared by normal training and feedback training.
        """
        notes: list[str] = []

        if X is None:
            raise ValueError(f"{source_name} feature matrix is None.")

        if len(X) == 0:
            raise ValueError(f"{source_name} feature matrix is empty.")

        if X.ndim != 2:
            raise ValueError(
                f"{source_name} feature matrix must be 2D; got shape {X.shape}."
            )

        actual_features = int(X.shape[1])
        expected_features = self.expected_feature_count()

        notes.append(f"{source_name} sample count: {len(X)}")
        notes.append(f"{source_name} feature count: {actual_features}")
        notes.append(f"Expected feature count from config: {expected_features}")

        if actual_features != expected_features:
            raise ValueError(
                f"{source_name} feature mismatch: expected {expected_features} "
                f"features for {self.config.target_image_size}x"
                f"{self.config.target_image_size}, got {actual_features}."
            )

        root = int(np.sqrt(actual_features))
        if root * root != actual_features:
            raise ValueError(
                f"{source_name} feature count {actual_features} is not a square image."
            )

        notes.append(f"{source_name} target image size confirmed: {root}x{root}")
        return notes

    def validate_label_vocabulary(
        self,
        y: np.ndarray,
        source_name: str,
    ) -> list[str]:
        """
        Validate that labels are inside the active config vocabulary.
        """
        notes: list[str] = []

        if y is None:
            raise ValueError(f"{source_name} labels are None.")

        if len(y) == 0:
            raise ValueError(f"{source_name} labels are empty.")

        found_labels = sorted(str(label) for label in np.unique(y))
        allowed_labels = sorted(str(label) for label in self.config.class_labels)

        notes.append(f"{source_name} labels found: {found_labels}")
        notes.append(f"Allowed labels from config: {allowed_labels}")

        unknown_labels = sorted(set(found_labels) - set(allowed_labels))

        if unknown_labels:
            raise ValueError(
                f"{source_name} contains labels outside active vocabulary: "
                f"{unknown_labels}. Allowed labels: {allowed_labels}"
            )

        return notes

    def validate_training_arrays(
        self,
        X: np.ndarray,
        y: np.ndarray,
        source_name: str,
    ) -> list[str]:
        """
        Validate features and labels together.
        """
        notes: list[str] = []

        if len(X) != len(y):
            raise ValueError(
                f"{source_name} X/y length mismatch: len(X)={len(X)}, len(y)={len(y)}."
            )

        notes.extend(self.validate_feature_matrix(X, source_name))
        notes.extend(self.validate_label_vocabulary(y, source_name))

        return notes

    def build_model(self):
        """
        Build the classifier selected by config.model_type.
        """
        return build_model_from_config(self.config)

    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train and validation sets.
        """
        return train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )

    def fit_scaler(self, X_train: np.ndarray) -> StandardScaler:
        """
        Fit the feature scaler on training data only.
        """
        scaler = StandardScaler()
        scaler.fit(X_train)
        return scaler

    def augment_training_data(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        native_image_size: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        Optionally augment TRAINING data only.
        """
        notes: list[str] = []

        if not self.config.augmentation.enabled:
            return X_train, y_train, notes

        augmenter = DatasetAugmenter(self.config.augmentation, random_seed=42)
        X_aug, y_aug = augmenter.augment_dataset(
            X=X_train,
            y=y_train,
            source_size=native_image_size,
        )

        notes.append(
            "Training augmentation enabled: "
            f"mode={self.config.augmentation.mode}, "
            f"grid_size={self.config.augmentation.transform_grid_size}, "
            f"include_identity={self.config.augmentation.include_identity}"
        )
        notes.append(
            f"Training samples before augmentation: {len(X_train)}; "
            f"after augmentation: {len(X_aug)}"
        )

        if self.config.augmentation.mode == "random":
            notes.append(
                "Random augmentation samples per image: "
                f"{self.config.augmentation.random_samples_per_image}"
            )

        if self.config.augmentation.thickness_values:
            notes.append(
                "Thickness augmentation values: "
                f"{self.config.augmentation.thickness_values}"
            )

        return X_aug, y_aug, notes

    def make_report(
        self,
        bundle: DatasetBundle,
        X_train: np.ndarray,
        X_val: np.ndarray,
        val_acc: float,
        status: str,
        archive_result,
    ) -> TrainingReport:
        """
        Build the training report for this run.
        """
        report = TrainingReport(
            dataset_name=bundle.name,
            target_image_size=self.config.target_image_size,
            n_features=self.config.n_features,
            n_train_samples=len(X_train),
            n_val_samples=len(X_val),
            n_custom_train_samples=0,
            n_custom_val_samples=0,
            baseline_accuracy=val_acc,
            baseline_status=status,
            baseline_target=self.config.target_validation_threshold,
            custom_accuracy=None,
            custom_status=None,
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
            augmentation_enabled=self.config.augmentation.enabled,
            augmentation_mode=(
                self.config.augmentation.mode if self.config.augmentation.enabled else None
            ),
            augmentation_include_identity=(
                self.config.augmentation.include_identity
                if self.config.augmentation.enabled
                else None
            ),
            augmentation_grid_size=(
                self.config.augmentation.transform_grid_size
                if self.config.augmentation.enabled
                else None
            ),
            augmentation_random_samples_per_image=(
                self.config.augmentation.random_samples_per_image
                if self.config.augmentation.enabled
                and self.config.augmentation.mode == "random"
                else None
            ),
            augmentation_thickness_values=(
                list(self.config.augmentation.thickness_values)
                if self.config.augmentation.enabled
                else []
            ),
            class_labels=self.config.class_labels,
        )

        report.add_note(f"trainer: {self.trainer_name}")
        report.add_note(f"dataset native image size: {bundle.native_image_size}")
        report.add_note(
            f"model type: {getattr(self.config, 'model_type', 'logistic_regression')}"
        )

        experiment_name = getattr(self.config, "experiment_name", None)
        if experiment_name:
            report.add_note(f"experiment name: {experiment_name}")

        return report

    def save_report(self, report: TrainingReport) -> Path:
        """
        Save both JSON and text versions of the training report.
        """
        safe_time = report.timestamp.replace(":", "-").replace(" ", "_")
        json_path = self.config.reports_dir / f"training_report_{safe_time}.json"
        text_path = self.config.reports_dir / f"training_report_{safe_time}.txt"

        self.reporting_service.save_report(report, json_path)
        self.reporting_service.save_text_report(report, text_path)

        return text_path

    def build_training_metadata(
        self,
        bundle: DatasetBundle,
        val_acc: float,
        status: str,
        n_train_before_aug: int,
        n_train_after_aug: int,
        n_val_samples: int,
        report_path: Path | None = None,
    ) -> dict:
        """
        Build metadata saved beside the model/scaler artifacts.
        """
        metadata = self.repository.build_metadata(
            {
                "trainer_name": self.trainer_name,
                "run_mode": getattr(self.config, "run_mode", "baseline"),
                "model_type": getattr(self.config, "model_type", "logistic_regression"),
                "experiment_name": getattr(self.config, "experiment_name", None),
                "dataset_native_image_size": list(bundle.native_image_size),
                "validation_accuracy": float(val_acc),
                "readiness_status": status,
                "n_train_samples_before_augmentation": int(n_train_before_aug),
                "n_train_samples_after_augmentation": int(n_train_after_aug),
                "n_val_samples": int(n_val_samples),
                "report_path": str(report_path) if report_path else None,
            }
        )

        return metadata

    def train(self) -> TrainArtifacts:
        """
        Run the full baseline training workflow.
        """
        bundle = self.load_training_bundle()
        X, y = self.prepare_features(bundle)

        X_train, X_val, y_train, y_val = self.split_data(X, y)

        X_train_final, y_train_final, aug_notes = self.augment_training_data(
            X_train=X_train,
            y_train=y_train,
            native_image_size=(
                self.config.target_image_size,
                self.config.target_image_size,
            ),
        )

        n_train_before_aug = len(X_train)
        n_train_after_aug = len(X_train_final)

        scaler = self.fit_scaler(X_train_final)
        X_train_scaled = scaler.transform(X_train_final)
        X_val_scaled = scaler.transform(X_val)

        model = self.build_model()
        model.fit(X_train_scaled, y_train_final)

        y_val_pred = model.predict(X_val_scaled)
        val_acc = accuracy_score(y_val, y_val_pred)
        status = self.config.readiness_label(val_acc)

        metadata = self.build_training_metadata(
            bundle=bundle,
            val_acc=val_acc,
            status=status,
            n_train_before_aug=n_train_before_aug,
            n_train_after_aug=n_train_after_aug,
            n_val_samples=len(X_val),
            report_path=None,
        )

        archive_result = self.repository.replace_current_with_archive(
            model,
            scaler,
            metadata=metadata,
        )

        report = self.make_report(
            bundle=bundle,
            X_train=X_train_final,
            X_val=X_val,
            val_acc=val_acc,
            status=status,
            archive_result=archive_result,
        )

        report.n_train_samples_before_augmentation = n_train_before_aug
        report.n_train_samples_after_augmentation = n_train_after_aug

        for note in aug_notes:
            report.add_note(note)

        report_path = self.save_report(report)

        # Update metadata once the report path exists.
        metadata["report_path"] = str(report_path)
        metadata_path = self.repository._metadata_path_for_current_config()
        self.repository.save_metadata(metadata_path, metadata)

        print()
        print("===== TRAINING COMPLETE =====")
        print(f"Trainer: {self.trainer_name}")
        print(f"Dataset: {bundle.name}")
        print(f"Model type: {getattr(self.config, 'model_type', 'logistic_regression')}")
        print(f"Validation accuracy: {val_acc:.4f}")
        print(f"Readiness status: {status}")
        print(f"Current model path: {self.config.current_model_path}")
        print(f"Current scaler path: {self.config.current_scaler_path}")
        print(f"Current metadata path: {metadata_path}")
        print(f"Report path: {report_path}")

        return TrainArtifacts(
            model=model,
            scaler=scaler,
            report=report,
            report_path=report_path,
        )