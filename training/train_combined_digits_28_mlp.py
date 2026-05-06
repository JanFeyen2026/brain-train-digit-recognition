from __future__ import annotations

"""
Focused Combined-Dataset Grid Trainer

Replace:
    training/train_combined_digits_28_mlp.py

Run from project root:
    python -m training.train_combined_digits_28_mlp *> reports\combined_digits_28_mlp_stdout.log

Goal:
- Run a focused combined-dataset grid.
- Keep target size fixed at 28x28.
- Keep model fixed as MLP.
- Compare dataset mixtures and balancing.
- Save each candidate to temp.
- Promote the best successful candidate to current/, best/, and legacy paths.

This grid is intentionally smaller and smarter than the huge model grid.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import csv
import json
import shutil
import time
import traceback

import numpy as np

from recognition.core.feature_resizer import FeatureResizer
from recognition.datasets.base import DatasetBundle
from recognition.datasets.mnist import MNISTDigitsAdapter
from recognition.datasets.usps import USPSDigitsAdapter
from recognition.datasets.sklearn_digits import SklearnDigitsAdapter
from training.base_trainer import BaseTrainer
from training.config import get_default_training_config


# ============================================================
# FIXED GRID SETTINGS
# ============================================================
# These stay fixed for this experiment.
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TARGET_IMAGE_SIZE = 28
MODEL_TYPE = "mlp"
VOCAB_MODE = "basic"

COMPARISON_NAME = "combined_digits_28_mlp_grid"

TEMP_ARTIFACT_SUBDIR = "combined_grid_temp"

PROMOTE_BEST_TO_CURRENT = True
COPY_BEST_TO_LEGACY_PATHS = True
KEEP_TEMP_ARTIFACTS = True

SAVE_CSV = True
SAVE_JSON = True


# ============================================================
# AUGMENTATION BLOCKS
# ============================================================

AUG_OFF = {
    "name": "aug_off",
    "enabled": False,
    "mode": "random",
    "include_identity": True,
    "rotation_values": [-5.0, 0.0, 5.0],
    "x_shift_values": [-0.05, 0.0, 0.05],
    "y_shift_values": [-0.05, 0.0, 0.05],
    "scale_values": [0.95, 1.0, 1.05],
    "thickness_values": [0],
    "random_samples_per_image": 2,
}

RANDOM_LIGHT = {
    "name": "random_light",
    "enabled": True,
    "mode": "random",
    "include_identity": True,
    "rotation_values": [-5.0, 0.0, 5.0],
    "x_shift_values": [-0.05, 0.0, 0.05],
    "y_shift_values": [-0.05, 0.0, 0.05],
    "scale_values": [0.95, 1.0, 1.05],
    "thickness_values": [0],
    "random_samples_per_image": 1,
}


# ============================================================
# GRID CANDIDATES
# ============================================================
# What we are testing:
#
# 1. MNIST only control
# 2. MNIST + USPS
# 3. MNIST + sklearn_digits
# 4. MNIST + USPS + sklearn_digits
# 5. balanced all datasets, capped at 10k each
# 6. balanced all datasets, capped at 10k each, light augmentation
#
# Fixed across all:
# - target size = 28x28
# - model = MLP
# - vocab = basic digits only
# ============================================================

GRID_CANDIDATES = [
    {
        "name": "mnist_only_control",
        "datasets": ["mnist"],
        "max_samples_per_dataset": None,
        "augmentation": AUG_OFF,
    },
    {
        "name": "mnist_plus_usps",
        "datasets": ["mnist", "usps"],
        "max_samples_per_dataset": None,
        "augmentation": AUG_OFF,
    },
    {
        "name": "mnist_plus_sklearn",
        "datasets": ["mnist", "sklearn_digits"],
        "max_samples_per_dataset": None,
        "augmentation": AUG_OFF,
    },
    {
        "name": "mnist_plus_usps_plus_sklearn",
        "datasets": ["mnist", "usps", "sklearn_digits"],
        "max_samples_per_dataset": None,
        "augmentation": AUG_OFF,
    },
    {
        "name": "balanced_10k_all",
        "datasets": ["mnist", "usps", "sklearn_digits"],
        "max_samples_per_dataset": 10000,
        "augmentation": AUG_OFF,
    },
    {
        "name": "balanced_10k_all_random_light",
        "datasets": ["mnist", "usps", "sklearn_digits"],
        "max_samples_per_dataset": 10000,
        "augmentation": RANDOM_LIGHT,
    },
]


# ============================================================
# RESULT STRUCTURE
# ============================================================

@dataclass
class CombinedGridResult:
    candidate_name: str
    datasets: list[str]
    max_samples_per_dataset: int | None
    target_image_size: int
    model_type: str
    augmentation_name: str
    augmentation_enabled: bool
    status: str
    accuracy: float | None
    readiness_status: str | None
    train_seconds: float
    report_path: str | None
    model_path: str | None
    scaler_path: str | None
    metadata_path: str | None
    experiment_name: str
    error_message: str | None = None


# ============================================================
# TRAINER
# ============================================================

class CombinedDigitsTrainer(BaseTrainer):
    """
    BaseTrainer subclass that combines selected digit datasets.
    """

    def __init__(
        self,
        config,
        datasets_to_include: list[str],
        max_samples_per_dataset: int | None,
    ):
        super().__init__(config)
        self.datasets_to_include = datasets_to_include
        self.max_samples_per_dataset = max_samples_per_dataset
        self.resizer = FeatureResizer()
        self.combined_notes: list[str] = []

    @property
    def trainer_name(self) -> str:
        return "combined_digits_grid_trainer"

    def _load_one_bundle(self, dataset_name: str) -> DatasetBundle:
        if dataset_name == "mnist":
            return MNISTDigitsAdapter().load()

        if dataset_name == "usps":
            return USPSDigitsAdapter().load()

        if dataset_name == "sklearn_digits":
            return SklearnDigitsAdapter().load()

        raise ValueError(f"Unsupported dataset: {dataset_name}")

    def _limit_samples(self, bundle: DatasetBundle) -> DatasetBundle:
        if self.max_samples_per_dataset is None:
            return bundle

        n = min(self.max_samples_per_dataset, bundle.n_samples)

        return DatasetBundle(
            name=bundle.name,
            X=bundle.X[:n],
            y=bundle.y[:n],
            native_image_size=bundle.native_image_size,
            class_labels=bundle.class_labels,
        )

    def _normalize_to_0_255(self, X: np.ndarray) -> np.ndarray:
        X = X.astype(np.float32)
        max_val = float(np.nanmax(X)) if X.size else 0.0

        if max_val <= 0:
            return X

        if max_val <= 1.5:
            return X * 255.0

        if max_val <= 16.5:
            return X * (255.0 / 16.0)

        return X

    def _resize_to_target(self, bundle: DatasetBundle) -> np.ndarray:
        target_size = (self.config.target_image_size, self.config.target_image_size)

        X = self._normalize_to_0_255(bundle.X)

        if bundle.native_image_size == target_size:
            return X.astype(np.float32)

        resize_result = self.resizer.resize_flattened_dataset(
            X=X,
            source_size=bundle.native_image_size,
            target_size=target_size,
            warn_on_shrink=True,
        )

        return resize_result.X_resized.astype(np.float32)

    def load_training_bundle(self) -> DatasetBundle:
        X_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        self.combined_notes = []

        for dataset_name in self.datasets_to_include:
            bundle = self._load_one_bundle(dataset_name)
            original_n = bundle.n_samples
            bundle = self._limit_samples(bundle)

            X_resized = self._resize_to_target(bundle)

            X_parts.append(X_resized)
            y_parts.append(bundle.y.astype(int))

            self.combined_notes.append(
                f"{bundle.name}: original_samples={original_n}, "
                f"used_samples={bundle.n_samples}, "
                f"native={bundle.native_image_size}, "
                f"target=({self.config.target_image_size}, {self.config.target_image_size})"
            )

        X_all = np.vstack(X_parts).astype(np.float32)
        y_all = np.concatenate(y_parts).astype(int)

        return DatasetBundle(
            name="combined_digits",
            X=X_all,
            y=y_all,
            native_image_size=(
                self.config.target_image_size,
                self.config.target_image_size,
            ),
            class_labels=[str(i) for i in range(10)],
        )

    def prepare_features(self, bundle: DatasetBundle):
        return bundle.X, bundle.y

    def make_report(
        self,
        bundle,
        X_train,
        X_val,
        val_acc,
        status,
        archive_result,
    ):
        report = super().make_report(
            bundle=bundle,
            X_train=X_train,
            X_val=X_val,
            val_acc=val_acc,
            status=status,
            archive_result=archive_result,
        )

        report.add_note("trainer: combined_digits_grid_trainer")
        report.add_note(f"datasets included: {self.datasets_to_include}")
        report.add_note(f"max samples per dataset: {self.max_samples_per_dataset}")
        report.add_note(f"target image size: {self.config.target_image_size}x{self.config.target_image_size}")
        report.add_note("all datasets normalized to 0-255 before resizing/combining")
        report.add_note(f"model type: {self.config.model_type}")
        report.add_note(f"augmentation enabled: {self.config.augmentation.enabled}")

        for note in self.combined_notes:
            report.add_note(note)

        return report


# ============================================================
# HELPERS
# ============================================================

def sanitize_name(text: str) -> str:
    return "".join(
        ch if ch.isalnum() or ch in {"_", "-", "."} else "_"
        for ch in str(text)
    )


def make_experiment_name(candidate: dict[str, Any]) -> str:
    return sanitize_name(
        f"{COMPARISON_NAME}_"
        f"{candidate['name']}_"
        f"{TARGET_IMAGE_SIZE}x{TARGET_IMAGE_SIZE}_"
        f"{MODEL_TYPE}_"
        f"{candidate['augmentation']['name']}"
    )


def get_temp_artifact_names(experiment_name: str) -> tuple[str, str, str]:
    return (
        f"{TEMP_ARTIFACT_SUBDIR}/{experiment_name}/model.joblib",
        f"{TEMP_ARTIFACT_SUBDIR}/{experiment_name}/scaler.joblib",
        f"{TEMP_ARTIFACT_SUBDIR}/{experiment_name}/metadata.json",
    )


def apply_augmentation_config(config, aug_cfg: dict[str, Any]) -> None:
    config.augmentation.enabled = bool(aug_cfg["enabled"])
    config.augmentation.mode = aug_cfg["mode"]
    config.augmentation.include_identity = bool(aug_cfg["include_identity"])
    config.augmentation.rotation_values = list(aug_cfg["rotation_values"])
    config.augmentation.x_shift_values = list(aug_cfg["x_shift_values"])
    config.augmentation.y_shift_values = list(aug_cfg["y_shift_values"])
    config.augmentation.scale_values = list(aug_cfg["scale_values"])
    config.augmentation.thickness_values = list(aug_cfg["thickness_values"])
    config.augmentation.random_samples_per_image = int(aug_cfg["random_samples_per_image"])


def build_config(candidate: dict[str, Any]):
    config = get_default_training_config(PROJECT_ROOT)

    experiment_name = make_experiment_name(candidate)
    model_name, scaler_name, metadata_name = get_temp_artifact_names(experiment_name)

    config.dataset_name = "combined_digits"
    config.target_image_size = TARGET_IMAGE_SIZE
    config.vocab_mode = VOCAB_MODE
    config.model_type = MODEL_TYPE
    config.experiment_name = experiment_name

    config.current_model_name = model_name
    config.current_scaler_name = scaler_name

    if hasattr(config, "current_metadata_name"):
        config.current_metadata_name = metadata_name

    apply_augmentation_config(config, candidate["augmentation"])

    config.ensure_dirs()
    config.current_model_path.parent.mkdir(parents=True, exist_ok=True)
    config.current_scaler_path.parent.mkdir(parents=True, exist_ok=True)
    config.current_metadata_path.parent.mkdir(parents=True, exist_ok=True)

    return config


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def write_metadata(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)


# ============================================================
# RUN ONE CANDIDATE
# ============================================================

def run_one_candidate(candidate: dict[str, Any]) -> CombinedGridResult:
    start = time.time()
    experiment_name = make_experiment_name(candidate)

    print()
    print("=" * 110)
    print(f"RUNNING CANDIDATE: {candidate['name']}")
    print("=" * 110)
    print(f"Experiment       : {experiment_name}")
    print(f"Datasets         : {candidate['datasets']}")
    print(f"Max per dataset  : {candidate['max_samples_per_dataset']}")
    print(f"Target size      : {TARGET_IMAGE_SIZE}x{TARGET_IMAGE_SIZE}")
    print(f"Model            : {MODEL_TYPE}")
    print(f"Augmentation     : {candidate['augmentation']['name']}")
    print("=" * 110)

    try:
        config = build_config(candidate)

        trainer = CombinedDigitsTrainer(
            config=config,
            datasets_to_include=candidate["datasets"],
            max_samples_per_dataset=candidate["max_samples_per_dataset"],
        )

        artifacts = trainer.train()
        trainer.save_report(artifacts.report)

        elapsed = round(time.time() - start, 2)

        metadata_payload = {
            "experiment_name": experiment_name,
            "candidate_name": candidate["name"],
            "datasets": candidate["datasets"],
            "max_samples_per_dataset": candidate["max_samples_per_dataset"],
            "target_image_size": TARGET_IMAGE_SIZE,
            "feature_count": TARGET_IMAGE_SIZE * TARGET_IMAGE_SIZE,
            "model_type": MODEL_TYPE,
            "vocab_mode": VOCAB_MODE,
            "augmentation": candidate["augmentation"],
            "validation_accuracy": artifacts.report.baseline_accuracy,
            "readiness_status": artifacts.report.baseline_status,
            "report_path": str(artifacts.report_path),
            "model_path": str(config.current_model_path),
            "scaler_path": str(config.current_scaler_path),
            "metadata_path": str(config.current_metadata_path),
        }

        write_metadata(config.current_metadata_path, metadata_payload)

        return CombinedGridResult(
            candidate_name=candidate["name"],
            datasets=candidate["datasets"],
            max_samples_per_dataset=candidate["max_samples_per_dataset"],
            target_image_size=TARGET_IMAGE_SIZE,
            model_type=MODEL_TYPE,
            augmentation_name=candidate["augmentation"]["name"],
            augmentation_enabled=bool(candidate["augmentation"]["enabled"]),
            status="success",
            accuracy=artifacts.report.baseline_accuracy,
            readiness_status=artifacts.report.baseline_status,
            train_seconds=elapsed,
            report_path=str(artifacts.report_path),
            model_path=str(config.current_model_path),
            scaler_path=str(config.current_scaler_path),
            metadata_path=str(config.current_metadata_path),
            experiment_name=experiment_name,
            error_message=None,
        )

    except Exception as exc:
        traceback.print_exc()
        elapsed = round(time.time() - start, 2)

        return CombinedGridResult(
            candidate_name=candidate["name"],
            datasets=candidate["datasets"],
            max_samples_per_dataset=candidate["max_samples_per_dataset"],
            target_image_size=TARGET_IMAGE_SIZE,
            model_type=MODEL_TYPE,
            augmentation_name=candidate["augmentation"]["name"],
            augmentation_enabled=bool(candidate["augmentation"]["enabled"]),
            status="failed",
            accuracy=None,
            readiness_status=None,
            train_seconds=elapsed,
            report_path=None,
            model_path=None,
            scaler_path=None,
            metadata_path=None,
            experiment_name=experiment_name,
            error_message=str(exc),
        )


# ============================================================
# PROMOTION / RESULTS
# ============================================================

def get_successful(results: list[CombinedGridResult]) -> list[CombinedGridResult]:
    return [
        result for result in results
        if result.status == "success" and result.accuracy is not None
    ]


def get_best_result(results: list[CombinedGridResult]) -> CombinedGridResult | None:
    successful = get_successful(results)

    if not successful:
        return None

    return sorted(
        successful,
        key=lambda r: (r.accuracy or -1, -r.train_seconds),
        reverse=True,
    )[0]


def results_to_sorted_dicts(results: list[CombinedGridResult]) -> list[dict[str, Any]]:
    return sorted(
        [asdict(result) for result in results],
        key=lambda row: (
            row["status"] == "success",
            row["accuracy"] if row["accuracy"] is not None else -1,
            -row["train_seconds"],
        ),
        reverse=True,
    )


def promote_best(results: list[CombinedGridResult]) -> dict[str, Any]:
    best = get_best_result(results)

    if best is None:
        return {
            "promoted": False,
            "reason": "No successful candidate.",
        }

    if best.model_path is None or best.scaler_path is None:
        return {
            "promoted": False,
            "reason": "Best candidate missing model/scaler path.",
            "best_result": asdict(best),
        }

    src_model = Path(best.model_path)
    src_scaler = Path(best.scaler_path)
    src_metadata = Path(best.metadata_path) if best.metadata_path else None

    artifact_dir = PROJECT_ROOT / "model_artifacts"

    best_model = artifact_dir / "best" / "model.joblib"
    best_scaler = artifact_dir / "best" / "scaler.joblib"
    best_metadata = artifact_dir / "best" / "metadata.json"

    current_model = artifact_dir / "current" / "model.joblib"
    current_scaler = artifact_dir / "current" / "scaler.joblib"
    current_metadata = artifact_dir / "current" / "metadata.json"

    copy_file(src_model, best_model)
    copy_file(src_scaler, best_scaler)

    if src_metadata and src_metadata.exists():
        copy_file(src_metadata, best_metadata)
    else:
        write_metadata(best_metadata, {})

    if PROMOTE_BEST_TO_CURRENT:
        copy_file(src_model, current_model)
        copy_file(src_scaler, current_scaler)
        copy_file(best_metadata, current_metadata)

    if COPY_BEST_TO_LEGACY_PATHS:
        copy_file(src_model, artifact_dir / "digit_logistic_model.joblib")
        copy_file(src_scaler, artifact_dir / "digit_scaler.joblib")

    final_metadata = {
        "selected_as_best": True,
        "selection_rule": "highest validation accuracy from focused combined 28x28 MLP grid",
        "best_result": asdict(best),
        "best_model_path": str(best_model),
        "best_scaler_path": str(best_scaler),
        "best_metadata_path": str(best_metadata),
        "current_model_path": str(current_model),
        "current_scaler_path": str(current_scaler),
        "current_metadata_path": str(current_metadata),
    }

    write_metadata(best_metadata, final_metadata)

    if PROMOTE_BEST_TO_CURRENT:
        write_metadata(current_metadata, final_metadata)

    return {
        "promoted": True,
        "best_result": asdict(best),
        "best_model_path": str(best_model),
        "best_scaler_path": str(best_scaler),
        "best_metadata_path": str(best_metadata),
        "current_model_path": str(current_model),
        "current_scaler_path": str(current_scaler),
        "current_metadata_path": str(current_metadata),
    }


def save_results(results: list[CombinedGridResult], promotion_info: dict[str, Any]) -> tuple[Path, Path]:
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    csv_path = reports_dir / f"{COMPARISON_NAME}_results.csv"
    json_path = reports_dir / f"{COMPARISON_NAME}_results.json"

    rows = results_to_sorted_dicts(results)

    if SAVE_CSV and rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    if SAVE_JSON:
        payload = {
            "comparison_name": COMPARISON_NAME,
            "fixed_settings": {
                "target_image_size": TARGET_IMAGE_SIZE,
                "model_type": MODEL_TYPE,
                "vocab_mode": VOCAB_MODE,
            },
            "grid_candidates": GRID_CANDIDATES,
            "promotion_info": promotion_info,
            "results": [asdict(r) for r in results],
            "results_sorted": rows,
        }

        with json_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4)

    return csv_path, json_path


def print_summary(results: list[CombinedGridResult], promotion_info: dict[str, Any]) -> None:
    rows = results_to_sorted_dicts(results)

    print()
    print("#" * 120)
    print("COMBINED GRID RESULTS")
    print("#" * 120)
    print(
        f"{'CANDIDATE':<36} "
        f"{'AUG':<14} "
        f"{'MAX/DATA':<10} "
        f"{'ACC':<10} "
        f"{'READY':<18} "
        f"{'SEC':<8} "
        f"{'STATUS':<10}"
    )
    print("-" * 120)

    for row in rows:
        acc = f"{row['accuracy']:.4f}" if row["accuracy"] is not None else "--"

        print(
            f"{row['candidate_name']:<36} "
            f"{row['augmentation_name']:<14} "
            f"{str(row['max_samples_per_dataset']):<10} "
            f"{acc:<10} "
            f"{str(row['readiness_status']):<18} "
            f"{row['train_seconds']:<8} "
            f"{row['status']:<10}"
        )

    print()
    print("#" * 120)
    print("BEST PROMOTION")
    print("#" * 120)

    if not promotion_info.get("promoted"):
        print("Promoted: No")
        print("Reason:", promotion_info.get("reason"))
        return

    best = promotion_info["best_result"]

    print("Promoted: Yes")
    print(f"Best candidate : {best['candidate_name']}")
    print(f"Datasets       : {best['datasets']}")
    print(f"Max per dataset: {best['max_samples_per_dataset']}")
    print(f"Augmentation   : {best['augmentation_name']}")
    print(f"Accuracy       : {best['accuracy']:.4f}")
    print(f"Model path     : {promotion_info['current_model_path']}")
    print(f"Scaler path    : {promotion_info['current_scaler_path']}")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    print()
    print("#" * 120)
    print("STARTING FOCUSED COMBINED 28x28 MLP GRID")
    print("#" * 120)
    print(f"Project root      : {PROJECT_ROOT}")
    print(f"Target image size : {TARGET_IMAGE_SIZE}x{TARGET_IMAGE_SIZE}")
    print(f"Model type        : {MODEL_TYPE}")
    print(f"Vocab mode        : {VOCAB_MODE}")
    print(f"Candidates        : {len(GRID_CANDIDATES)}")
    print("#" * 120)

    results: list[CombinedGridResult] = []

    for idx, candidate in enumerate(GRID_CANDIDATES, start=1):
        print()
        print(f"[{idx}/{len(GRID_CANDIDATES)}] {candidate['name']}")

        result = run_one_candidate(candidate)
        results.append(result)

        if result.status == "success":
            print(
                f"RESULT: SUCCESS | acc={result.accuracy:.4f} | "
                f"status={result.readiness_status} | seconds={result.train_seconds}"
            )
        else:
            print(f"RESULT: FAILED | error={result.error_message}")

    promotion_info = promote_best(results)
    csv_path, json_path = save_results(results, promotion_info)

    print_summary(results, promotion_info)

    print()
    print("#" * 120)
    print("FILES")
    print("#" * 120)
    print(f"CSV : {csv_path}")
    print(f"JSON: {json_path}")
    print("#" * 120)
    print()
    print("Test with:")
    print("  python -m streamlit run app\\single_digit_tester.py")
    print("  python -m streamlit run game\\brain_train_stroke_app.py")


if __name__ == "__main__":
    main()
