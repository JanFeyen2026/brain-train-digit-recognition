from __future__ import annotations

"""
Dataset × Model Comparison Runner

Purpose
-------
This script compares selected datasets against selected model algorithms using
one shared configuration section at the top.

What this version does
----------------------
1. Runs selected dataset × selected model combinations.
2. Saves each comparison run into a temporary artifact folder.
3. Records accuracy, readiness, paths, errors, and timing.
4. Picks the best successful run by validation accuracy.
5. Copies only the best run into:
   - model_artifacts/current/
   - model_artifacts/best/
   - old V1 compatibility paths:
        model_artifacts/digit_logistic_model.joblib
        model_artifacts/digit_scaler.joblib
6. Saves JSON and CSV comparison summaries.

Run from project root:
    python -m training.compare_datasets_and_models
"""

from dataclasses import asdict, dataclass
from pathlib import Path
import csv
import json
import shutil
import time
import traceback

from training.config import get_default_training_config

from training.mnist_trainer import MNISTTrainer
from training.sklearn_trainer import SklearnTrainer
from training.usps_trainer import USPSTrainer
from training.mixed_feedback_trainer import AdapterMixedFeedbackTrainer

from recognition.datasets.mnist import MNISTDigitsAdapter
from recognition.datasets.sklearn_digits import SklearnDigitsAdapter
from recognition.datasets.usps import USPSDigitsAdapter


# ============================================================
# CONFIGURATION
# ============================================================
# Edit this section only for normal experiment changes.
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Options:
# - "baseline"
# - "mixed_feedback"
RUN_MODE = "baseline"

# Options:
# - "sklearn_digits"
# - "usps"
# - "mnist"
DATASETS_TO_TEST = [
    "sklearn_digits",
    "usps",
    "mnist",
]

# Options:
# - "logistic_regression"
# - "mlp"
# - "random_forest"
# - "extra_trees"
# - "svm"
MODEL_TYPES = [
    "logistic_regression",
    "mlp",
    "random_forest",
    "extra_trees",
    "svm",
]

# If True:
#   sklearn_digits -> 8x8
#   usps           -> 16x16
#   mnist          -> 28x28
#
# If False:
#   all datasets are forced into FORCE_TARGET_SIZE.
USE_NATIVE_TARGET_SIZE = True

TARGET_SIZE_BY_DATASET = {
    "sklearn_digits": 8,
    "usps": 16,
    "mnist": 28,
}

FORCE_TARGET_SIZE = 28

# Keep this "basic" until you have real training data for "-", ".", "/".
VOCAB_MODE = "basic"

# Recommended: keep augmentation off until visually audited.
AUGMENTATION_ENABLED = False
AUGMENTATION_MODE = "random"
AUGMENTATION_INCLUDE_IDENTITY = True
AUGMENTATION_ROTATION_VALUES = [-10.0, -5.0, 0.0, 5.0, 10.0]
AUGMENTATION_X_SHIFT_VALUES = [-0.1, 0.0, 0.1]
AUGMENTATION_Y_SHIFT_VALUES = [-0.1, 0.0, 0.1]
AUGMENTATION_SCALE_VALUES = [0.9, 1.0, 1.1]
AUGMENTATION_THICKNESS_VALUES = [0]
AUGMENTATION_RANDOM_SAMPLES_PER_IMAGE = 6

# Optional: skip slow/bad combinations.
# Example:
# SKIP_COMBINATIONS = {("mnist", "svm")}
SKIP_COMBINATIONS: set[tuple[str, str]] = set()

# Artifact behavior.
# Each comparison run saves here:
#   model_artifacts/compare_temp/<run_id>/
#
# Best run gets copied here:
#   model_artifacts/best/
#   model_artifacts/current/
#
# And also old-school V1 compatibility paths:
#   model_artifacts/digit_logistic_model.joblib
#   model_artifacts/digit_scaler.joblib
USE_TEMP_ARTIFACTS_FOR_EACH_RUN = True
KEEP_TEMP_RUN_ARTIFACTS = True
SAVE_NAMED_BEST_ARTIFACTS = True
PROMOTE_BEST_TO_CURRENT = True
COPY_BEST_TO_LEGACY_PATHS = True

TEMP_ARTIFACT_SUBDIR = "compare_temp"

COMPARISON_NAME = "compare_dataset_model"
SAVE_JSON = True
SAVE_CSV = True

RUN_NOTES = [
    "Dataset x model comparison run from training/compare_datasets_and_models.py.",
    f"Run mode: {RUN_MODE}.",
    f"Datasets tested: {DATASETS_TO_TEST}.",
    f"Models tested: {MODEL_TYPES}.",
    f"Use native target size: {USE_NATIVE_TARGET_SIZE}.",
    f"Vocabulary mode: {VOCAB_MODE}.",
    f"Augmentation enabled: {AUGMENTATION_ENABLED}.",
    f"Temp artifacts enabled: {USE_TEMP_ARTIFACTS_FOR_EACH_RUN}.",
    f"Promote best to current: {PROMOTE_BEST_TO_CURRENT}.",
]


# ============================================================
# RESULT STRUCTURE
# ============================================================

@dataclass
class CompareResult:
    run_mode: str
    dataset_name: str
    model_type: str
    target_image_size: int
    vocab_mode: str
    augmentation_enabled: bool
    augmentation_mode: str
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
# NAME / PATH HELPERS
# ============================================================

def sanitize_name(text: str) -> str:
    """Return a filesystem-safe name."""
    chars: list[str] = []

    for ch in str(text):
        if ch.isalnum() or ch in {"_", "-", "."}:
            chars.append(ch)
        else:
            chars.append("_")

    return "".join(chars)


def make_run_id(dataset_name: str, model_type: str, target_size: int) -> str:
    """Create a readable run ID that includes important run conditions."""
    return sanitize_name(
        f"{COMPARISON_NAME}_{RUN_MODE}_"
        f"{dataset_name}_{target_size}x{target_size}_"
        f"{VOCAB_MODE}_{model_type}"
    )


def get_target_size_for_dataset(dataset_name: str) -> int:
    """Return target image size using native-size or forced-size strategy."""
    if USE_NATIVE_TARGET_SIZE:
        if dataset_name not in TARGET_SIZE_BY_DATASET:
            raise ValueError(
                f"Missing target size for dataset '{dataset_name}'. "
                f"Known target sizes: {TARGET_SIZE_BY_DATASET}"
            )
        return TARGET_SIZE_BY_DATASET[dataset_name]

    return FORCE_TARGET_SIZE


def ensure_artifact_dirs() -> None:
    """Ensure all comparison/current/best directories exist."""
    artifact_dir = PROJECT_ROOT / "model_artifacts"

    (artifact_dir / "current").mkdir(parents=True, exist_ok=True)
    (artifact_dir / "best").mkdir(parents=True, exist_ok=True)
    (artifact_dir / TEMP_ARTIFACT_SUBDIR).mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "reports").mkdir(parents=True, exist_ok=True)


def get_temp_run_dir(run_id: str) -> Path:
    """Return temp artifact folder for one comparison run."""
    return PROJECT_ROOT / "model_artifacts" / TEMP_ARTIFACT_SUBDIR / run_id


def get_temp_artifact_names(run_id: str) -> tuple[str, str, str]:
    """
    Return artifact names relative to model_artifacts.

    ModelConfig builds paths as:
        artifact_dir / current_model_name
        artifact_dir / current_scaler_name
        artifact_dir / current_metadata_name
    """
    model_name = f"{TEMP_ARTIFACT_SUBDIR}/{run_id}/model.joblib"
    scaler_name = f"{TEMP_ARTIFACT_SUBDIR}/{run_id}/scaler.joblib"
    metadata_name = f"{TEMP_ARTIFACT_SUBDIR}/{run_id}/metadata.json"

    return model_name, scaler_name, metadata_name


# ============================================================
# TRAINER / ADAPTER BUILDERS
# ============================================================

def build_baseline_trainer(cfg):
    """Build the correct baseline trainer for cfg.dataset_name."""
    name = cfg.dataset_name.lower()

    if name == "mnist":
        return MNISTTrainer(cfg)

    if name == "sklearn_digits":
        return SklearnTrainer(cfg)

    if name == "usps":
        return USPSTrainer(cfg)

    raise ValueError(
        f"Unsupported dataset_name='{cfg.dataset_name}'. "
        "Supported values: mnist, sklearn_digits, usps"
    )


def build_primary_adapter(dataset_name: str):
    """Build the primary dataset adapter for mixed-feedback training."""
    name = dataset_name.lower()

    if name == "mnist":
        return MNISTDigitsAdapter()

    if name == "sklearn_digits":
        return SklearnDigitsAdapter()

    if name == "usps":
        return USPSDigitsAdapter()

    raise ValueError(
        f"Unsupported dataset_name='{dataset_name}'. "
        "Supported values: mnist, sklearn_digits, usps"
    )


def build_trainer_for_run_mode(cfg, run_mode: str):
    """Build the trainer for baseline or mixed-feedback mode."""
    if run_mode == "baseline":
        return build_baseline_trainer(cfg)

    if run_mode == "mixed_feedback":
        primary_adapter = build_primary_adapter(cfg.dataset_name)

        return AdapterMixedFeedbackTrainer(
            config=cfg,
            primary_adapter=primary_adapter,
            feedback_csv=cfg.custom_feedback_path,
        )

    raise ValueError(
        f"Unsupported RUN_MODE='{run_mode}'. "
        "Supported values: baseline, mixed_feedback"
    )


# ============================================================
# CONFIG BUILDER
# ============================================================

def build_config_for_run(dataset_name: str, model_type: str):
    """Build one fresh TrainingConfig for one dataset/model combination."""
    cfg = get_default_training_config(PROJECT_ROOT)

    cfg.dataset_name = dataset_name
    cfg.target_image_size = get_target_size_for_dataset(dataset_name)
    cfg.vocab_mode = VOCAB_MODE
    cfg.model_type = model_type

    cfg.augmentation.enabled = AUGMENTATION_ENABLED
    cfg.augmentation.mode = AUGMENTATION_MODE
    cfg.augmentation.include_identity = AUGMENTATION_INCLUDE_IDENTITY
    cfg.augmentation.rotation_values = list(AUGMENTATION_ROTATION_VALUES)
    cfg.augmentation.x_shift_values = list(AUGMENTATION_X_SHIFT_VALUES)
    cfg.augmentation.y_shift_values = list(AUGMENTATION_Y_SHIFT_VALUES)
    cfg.augmentation.scale_values = list(AUGMENTATION_SCALE_VALUES)
    cfg.augmentation.thickness_values = list(AUGMENTATION_THICKNESS_VALUES)
    cfg.augmentation.random_samples_per_image = AUGMENTATION_RANDOM_SAMPLES_PER_IMAGE

    cfg.experiment_name = make_run_id(
        dataset_name=cfg.dataset_name,
        model_type=cfg.model_type,
        target_size=cfg.target_image_size,
    )

    # Redirect each comparison run into a temp folder.
    if USE_TEMP_ARTIFACTS_FOR_EACH_RUN:
        model_name, scaler_name, metadata_name = get_temp_artifact_names(
            cfg.experiment_name
        )

        cfg.current_model_name = model_name
        cfg.current_scaler_name = scaler_name
        cfg.current_metadata_name = metadata_name

        cfg.current_model_path.parent.mkdir(parents=True, exist_ok=True)
        cfg.current_scaler_path.parent.mkdir(parents=True, exist_ok=True)
        cfg.current_metadata_path.parent.mkdir(parents=True, exist_ok=True)

    return cfg


# ============================================================
# RUN ONE COMBINATION
# ============================================================

def run_one_combo(dataset_name: str, model_type: str) -> CompareResult:
    """Train/evaluate one dataset/model combination."""
    target_size = get_target_size_for_dataset(dataset_name)
    experiment_name = make_run_id(dataset_name, model_type, target_size)

    if (dataset_name, model_type) in SKIP_COMBINATIONS:
        return CompareResult(
            run_mode=RUN_MODE,
            dataset_name=dataset_name,
            model_type=model_type,
            target_image_size=target_size,
            vocab_mode=VOCAB_MODE,
            augmentation_enabled=AUGMENTATION_ENABLED,
            augmentation_mode=AUGMENTATION_MODE,
            status="skipped",
            accuracy=None,
            readiness_status=None,
            train_seconds=0.0,
            report_path=None,
            model_path=None,
            scaler_path=None,
            metadata_path=None,
            experiment_name=experiment_name,
            error_message="Skipped by SKIP_COMBINATIONS.",
        )

    print()
    print("=" * 100)
    print(f"RUNNING: dataset={dataset_name} | model={model_type}")
    print("=" * 100)

    start = time.time()

    try:
        cfg = build_config_for_run(dataset_name, model_type)

        print("Config:")
        print(f"  run mode      : {RUN_MODE}")
        print(f"  dataset       : {cfg.dataset_name}")
        print(f"  target size   : {cfg.target_image_size}x{cfg.target_image_size}")
        print(f"  vocab         : {cfg.vocab_mode}")
        print(f"  model         : {cfg.model_type}")
        print(f"  augmentation  : {cfg.augmentation.enabled}")
        print(f"  experiment    : {cfg.experiment_name}")
        print(f"  model path    : {cfg.current_model_path}")
        print(f"  scaler path   : {cfg.current_scaler_path}")
        print(f"  metadata path : {cfg.current_metadata_path}")

        trainer = build_trainer_for_run_mode(cfg, RUN_MODE)
        artifacts = trainer.train()

        for note in RUN_NOTES:
            artifacts.report.add_note(note)

        artifacts.report.add_note(f"comparison dataset: {dataset_name}")
        artifacts.report.add_note(f"comparison model type: {model_type}")
        artifacts.report.add_note(f"comparison experiment name: {cfg.experiment_name}")
        artifacts.report.add_note(f"comparison model path: {cfg.current_model_path}")
        artifacts.report.add_note(f"comparison scaler path: {cfg.current_scaler_path}")
        artifacts.report.add_note(f"comparison metadata path: {cfg.current_metadata_path}")

        trainer.save_report(artifacts.report)

        elapsed = time.time() - start

        return CompareResult(
            run_mode=RUN_MODE,
            dataset_name=cfg.dataset_name,
            model_type=cfg.model_type,
            target_image_size=cfg.target_image_size,
            vocab_mode=cfg.vocab_mode,
            augmentation_enabled=cfg.augmentation.enabled,
            augmentation_mode=cfg.augmentation.mode,
            status="success",
            accuracy=artifacts.report.baseline_accuracy,
            readiness_status=artifacts.report.baseline_status,
            train_seconds=round(elapsed, 2),
            report_path=str(artifacts.report_path),
            model_path=str(cfg.current_model_path),
            scaler_path=str(cfg.current_scaler_path),
            metadata_path=str(cfg.current_metadata_path),
            experiment_name=cfg.experiment_name,
            error_message=None,
        )

    except Exception as exc:
        traceback.print_exc()
        elapsed = time.time() - start

        return CompareResult(
            run_mode=RUN_MODE,
            dataset_name=dataset_name,
            model_type=model_type,
            target_image_size=target_size,
            vocab_mode=VOCAB_MODE,
            augmentation_enabled=AUGMENTATION_ENABLED,
            augmentation_mode=AUGMENTATION_MODE,
            status="failed",
            accuracy=None,
            readiness_status=None,
            train_seconds=round(elapsed, 2),
            report_path=None,
            model_path=None,
            scaler_path=None,
            metadata_path=None,
            experiment_name=experiment_name,
            error_message=str(exc),
        )


# ============================================================
# SORTING / SUMMARY HELPERS
# ============================================================

def get_successful(results: list[CompareResult]) -> list[CompareResult]:
    """Return only successful results with numeric accuracy."""
    return [
        r for r in results
        if r.status == "success" and r.accuracy is not None
    ]


def sort_successful(results: list[CompareResult]) -> list[CompareResult]:
    """Sort successful results by accuracy descending, then time ascending."""
    return sorted(
        get_successful(results),
        key=lambda r: (
            r.accuracy if r.accuracy is not None else -1,
            -r.train_seconds,
        ),
        reverse=True,
    )


def get_best_result(results: list[CompareResult]) -> CompareResult | None:
    """Return the best successful result overall."""
    sorted_results = sort_successful(results)
    return sorted_results[0] if sorted_results else None


def get_top_n(results: list[CompareResult], n: int = 3) -> list[dict]:
    """Return top N successful runs as dictionaries."""
    return [asdict(r) for r in sort_successful(results)[:n]]


def get_best_per_dataset(results: list[CompareResult]) -> list[dict]:
    """Return the best successful model per dataset."""
    best: dict[str, CompareResult] = {}

    for result in sort_successful(results):
        if result.dataset_name not in best:
            best[result.dataset_name] = result

    return [asdict(v) for v in best.values()]


def results_to_sorted_dicts(results: list[CompareResult]) -> list[dict]:
    """Return all result dictionaries, successful rows first by accuracy."""
    return sorted(
        [asdict(r) for r in results],
        key=lambda row: (
            row["status"] == "success",
            row["accuracy"] if row["accuracy"] is not None else -1,
            -row["train_seconds"],
        ),
        reverse=True,
    )


# ============================================================
# BEST ARTIFACT PROMOTION
# ============================================================

def copy_file(source: Path, destination: Path) -> None:
    """Copy a file, creating parent folders first."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def write_best_metadata(
    best: CompareResult,
    best_model_path: Path,
    best_scaler_path: Path,
    best_metadata_path: Path,
    current_model_path: Path | None,
    current_scaler_path: Path | None,
    current_metadata_path: Path | None,
) -> None:
    """Write final best/current metadata."""
    payload = {
        "selected_as_best": True,
        "selection_rule": "highest validation accuracy among successful comparison runs",
        "best_result": asdict(best),
        "best_model_path": str(best_model_path),
        "best_scaler_path": str(best_scaler_path),
        "best_metadata_path": str(best_metadata_path),
        "current_model_path": str(current_model_path) if current_model_path else None,
        "current_scaler_path": str(current_scaler_path) if current_scaler_path else None,
        "current_metadata_path": str(current_metadata_path) if current_metadata_path else None,
        "legacy_model_path": str(PROJECT_ROOT / "model_artifacts" / "digit_logistic_model.joblib")
        if COPY_BEST_TO_LEGACY_PATHS
        else None,
        "legacy_scaler_path": str(PROJECT_ROOT / "model_artifacts" / "digit_scaler.joblib")
        if COPY_BEST_TO_LEGACY_PATHS
        else None,
    }

    with best_metadata_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)


def promote_best_artifacts(results: list[CompareResult]) -> dict:
    """
    Copy only the best run's model/scaler/metadata into best/current/legacy paths.
    """
    best = get_best_result(results)

    if best is None:
        return {
            "promoted": False,
            "reason": "No successful result found.",
        }

    if best.model_path is None or best.scaler_path is None:
        return {
            "promoted": False,
            "reason": "Best result is missing model/scaler path.",
            "best_result": asdict(best),
        }

    source_model = Path(best.model_path)
    source_scaler = Path(best.scaler_path)
    source_metadata = Path(best.metadata_path) if best.metadata_path else None

    if not source_model.exists() or not source_scaler.exists():
        return {
            "promoted": False,
            "reason": "Best source model/scaler files do not exist.",
            "best_result": asdict(best),
            "source_model": str(source_model),
            "source_scaler": str(source_scaler),
        }

    artifact_dir = PROJECT_ROOT / "model_artifacts"

    best_model_path = artifact_dir / "best" / "model.joblib"
    best_scaler_path = artifact_dir / "best" / "scaler.joblib"
    best_metadata_path = artifact_dir / "best" / "metadata.json"

    copy_file(source_model, best_model_path)
    copy_file(source_scaler, best_scaler_path)

    if source_metadata and source_metadata.exists():
        copy_file(source_metadata, best_metadata_path)
    else:
        best_metadata_path.parent.mkdir(parents=True, exist_ok=True)
        best_metadata_path.write_text("{}", encoding="utf-8")

    current_model_path = None
    current_scaler_path = None
    current_metadata_path = None

    if PROMOTE_BEST_TO_CURRENT:
        current_model_path = artifact_dir / "current" / "model.joblib"
        current_scaler_path = artifact_dir / "current" / "scaler.joblib"
        current_metadata_path = artifact_dir / "current" / "metadata.json"

        copy_file(source_model, current_model_path)
        copy_file(source_scaler, current_scaler_path)
        copy_file(best_metadata_path, current_metadata_path)

    if COPY_BEST_TO_LEGACY_PATHS:
        legacy_model_path = artifact_dir / "digit_logistic_model.joblib"
        legacy_scaler_path = artifact_dir / "digit_scaler.joblib"

        copy_file(source_model, legacy_model_path)
        copy_file(source_scaler, legacy_scaler_path)

    write_best_metadata(
        best=best,
        best_model_path=best_model_path,
        best_scaler_path=best_scaler_path,
        best_metadata_path=best_metadata_path,
        current_model_path=current_model_path,
        current_scaler_path=current_scaler_path,
        current_metadata_path=current_metadata_path,
    )

    # Keep current metadata identical to final best metadata.
    if PROMOTE_BEST_TO_CURRENT and current_metadata_path is not None:
        copy_file(best_metadata_path, current_metadata_path)

    return {
        "promoted": True,
        "best_result": asdict(best),
        "source_model": str(source_model),
        "source_scaler": str(source_scaler),
        "source_metadata": str(source_metadata) if source_metadata else None,
        "best_model_path": str(best_model_path),
        "best_scaler_path": str(best_scaler_path),
        "best_metadata_path": str(best_metadata_path),
        "current_model_path": str(current_model_path) if current_model_path else None,
        "current_scaler_path": str(current_scaler_path) if current_scaler_path else None,
        "current_metadata_path": str(current_metadata_path) if current_metadata_path else None,
        "legacy_model_path": str(artifact_dir / "digit_logistic_model.joblib")
        if COPY_BEST_TO_LEGACY_PATHS
        else None,
        "legacy_scaler_path": str(artifact_dir / "digit_scaler.joblib")
        if COPY_BEST_TO_LEGACY_PATHS
        else None,
    }


def cleanup_temp_artifacts(results: list[CompareResult]) -> None:
    """Delete temp run artifacts if KEEP_TEMP_RUN_ARTIFACTS is False."""
    if KEEP_TEMP_RUN_ARTIFACTS:
        return

    for result in results:
        run_dir = get_temp_run_dir(result.experiment_name)
        if run_dir.exists():
            shutil.rmtree(run_dir)


# ============================================================
# SAVE RESULTS
# ============================================================

def save_json_results(results: list[CompareResult], promotion_info: dict) -> Path:
    """Save full comparison payload as JSON."""
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    target_strategy = (
        "native"
        if USE_NATIVE_TARGET_SIZE
        else f"forced_{FORCE_TARGET_SIZE}x{FORCE_TARGET_SIZE}"
    )

    out_path = reports_dir / (
        f"{COMPARISON_NAME}_{RUN_MODE}_{target_strategy}_{VOCAB_MODE}.json"
    )

    payload = {
        "run_mode": RUN_MODE,
        "datasets_to_test": DATASETS_TO_TEST,
        "model_types": MODEL_TYPES,
        "use_native_target_size": USE_NATIVE_TARGET_SIZE,
        "target_size_by_dataset": TARGET_SIZE_BY_DATASET,
        "force_target_size": FORCE_TARGET_SIZE,
        "vocab_mode": VOCAB_MODE,
        "augmentation_enabled": AUGMENTATION_ENABLED,
        "augmentation_mode": AUGMENTATION_MODE,
        "augmentation_include_identity": AUGMENTATION_INCLUDE_IDENTITY,
        "augmentation_rotation_values": AUGMENTATION_ROTATION_VALUES,
        "augmentation_x_shift_values": AUGMENTATION_X_SHIFT_VALUES,
        "augmentation_y_shift_values": AUGMENTATION_Y_SHIFT_VALUES,
        "augmentation_scale_values": AUGMENTATION_SCALE_VALUES,
        "augmentation_thickness_values": AUGMENTATION_THICKNESS_VALUES,
        "augmentation_random_samples_per_image": AUGMENTATION_RANDOM_SAMPLES_PER_IMAGE,
        "use_temp_artifacts_for_each_run": USE_TEMP_ARTIFACTS_FOR_EACH_RUN,
        "keep_temp_run_artifacts": KEEP_TEMP_RUN_ARTIFACTS,
        "promote_best_to_current": PROMOTE_BEST_TO_CURRENT,
        "copy_best_to_legacy_paths": COPY_BEST_TO_LEGACY_PATHS,
        "skip_combinations": [list(x) for x in SKIP_COMBINATIONS],
        "run_notes": RUN_NOTES,
        "promotion_info": promotion_info,
        "results": [asdict(r) for r in results],
        "results_sorted": results_to_sorted_dicts(results),
        "top_3": get_top_n(results, n=3),
        "best_per_dataset": get_best_per_dataset(results),
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)

    return out_path


def save_csv_results(results: list[CompareResult]) -> Path:
    """Save comparison results as CSV."""
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    target_strategy = (
        "native"
        if USE_NATIVE_TARGET_SIZE
        else f"forced_{FORCE_TARGET_SIZE}x{FORCE_TARGET_SIZE}"
    )

    out_path = reports_dir / (
        f"{COMPARISON_NAME}_{RUN_MODE}_{target_strategy}_{VOCAB_MODE}.csv"
    )

    rows = results_to_sorted_dicts(results)

    if not rows:
        return out_path

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return out_path


# ============================================================
# PRINTING
# ============================================================

def print_table(results: list[CompareResult]) -> None:
    """Print compact sorted results table."""
    rows = results_to_sorted_dicts(results)

    print()
    print("#" * 100)
    print("SORTED RESULTS")
    print("#" * 100)
    print(
        f"{'DATASET':<18} "
        f"{'MODEL':<22} "
        f"{'SIZE':<8} "
        f"{'STATUS':<10} "
        f"{'ACCURACY':<10} "
        f"{'READY':<18} "
        f"{'SECONDS':<10}"
    )
    print("-" * 100)

    for row in rows:
        acc = f"{row['accuracy']:.4f}" if row["accuracy"] is not None else "--"
        size = f"{row['target_image_size']}x{row['target_image_size']}"
        ready = row["readiness_status"] or "--"

        print(
            f"{row['dataset_name']:<18} "
            f"{row['model_type']:<22} "
            f"{size:<8} "
            f"{row['status']:<10} "
            f"{acc:<10} "
            f"{ready:<18} "
            f"{row['train_seconds']:<10}"
        )


def print_top_summaries(results: list[CompareResult]) -> None:
    """Print top 3, best per dataset, and failed runs."""
    top_3 = get_top_n(results, n=3)
    best_per_dataset = get_best_per_dataset(results)
    failed = [r for r in results if r.status == "failed"]

    print()
    print("#" * 100)
    print("TOP 3 BEST RUNS")
    print("#" * 100)

    if not top_3:
        print("No successful runs.")
    else:
        for idx, row in enumerate(top_3, start=1):
            print(
                f"{idx}. dataset={row['dataset_name']} | "
                f"model={row['model_type']} | "
                f"size={row['target_image_size']}x{row['target_image_size']} | "
                f"accuracy={row['accuracy']:.4f} | "
                f"status={row['readiness_status']} | "
                f"seconds={row['train_seconds']}"
            )

    print()
    print("#" * 100)
    print("BEST MODEL PER DATASET")
    print("#" * 100)

    if not best_per_dataset:
        print("No successful dataset results.")
    else:
        for row in best_per_dataset:
            print(
                f"- {row['dataset_name']}: "
                f"{row['model_type']} | "
                f"accuracy={row['accuracy']:.4f} | "
                f"size={row['target_image_size']}x{row['target_image_size']}"
            )

    if failed:
        print()
        print("#" * 100)
        print("FAILED RUNS")
        print("#" * 100)

        for r in failed:
            print(
                f"- dataset={r.dataset_name} | "
                f"model={r.model_type} | "
                f"error={r.error_message}"
            )


def print_promotion_info(promotion_info: dict) -> None:
    """Print promotion summary."""
    print()
    print("#" * 100)
    print("BEST ARTIFACT PROMOTION")
    print("#" * 100)

    if not promotion_info.get("promoted"):
        print("Promoted: No")
        print("Reason:", promotion_info.get("reason"))
        return

    best = promotion_info["best_result"]

    print("Promoted: Yes")
    print(f"Best dataset       : {best['dataset_name']}")
    print(f"Best model         : {best['model_type']}")
    print(f"Best target size   : {best['target_image_size']}x{best['target_image_size']}")
    print(f"Best accuracy      : {best['accuracy']:.4f}")
    print(f"Best model path    : {promotion_info.get('best_model_path')}")
    print(f"Best scaler path   : {promotion_info.get('best_scaler_path')}")
    print(f"Best metadata path : {promotion_info.get('best_metadata_path')}")
    print(f"Current model path : {promotion_info.get('current_model_path')}")
    print(f"Current scaler path: {promotion_info.get('current_scaler_path')}")
    print(f"Legacy model path  : {promotion_info.get('legacy_model_path')}")
    print(f"Legacy scaler path : {promotion_info.get('legacy_scaler_path')}")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    """Run every selected dataset/model combination."""
    ensure_artifact_dirs()

    results: list[CompareResult] = []

    total_runs = len(DATASETS_TO_TEST) * len(MODEL_TYPES)
    run_counter = 0

    print()
    print("#" * 100)
    print("STARTING DATASET × MODEL COMPARISON")
    print("#" * 100)
    print(f"Project root           : {PROJECT_ROOT}")
    print(f"Run mode               : {RUN_MODE}")
    print(f"Datasets               : {DATASETS_TO_TEST}")
    print(f"Models                 : {MODEL_TYPES}")
    print(f"Use native target size : {USE_NATIVE_TARGET_SIZE}")
    print(f"Force target size      : {FORCE_TARGET_SIZE}")
    print(f"Vocabulary mode        : {VOCAB_MODE}")
    print(f"Augmentation enabled   : {AUGMENTATION_ENABLED}")
    print(f"Temp artifacts enabled : {USE_TEMP_ARTIFACTS_FOR_EACH_RUN}")
    print(f"Promote best current   : {PROMOTE_BEST_TO_CURRENT}")
    print(f"Copy best to legacy    : {COPY_BEST_TO_LEGACY_PATHS}")
    print(f"Total planned runs     : {total_runs}")
    print("#" * 100)

    for dataset_name in DATASETS_TO_TEST:
        for model_type in MODEL_TYPES:
            run_counter += 1

            print()
            print(f"[{run_counter}/{total_runs}] dataset={dataset_name} | model={model_type}")

            result = run_one_combo(dataset_name, model_type)
            results.append(result)

            if result.status == "success":
                print(
                    f"RESULT: SUCCESS | "
                    f"dataset={result.dataset_name} | "
                    f"model={result.model_type} | "
                    f"accuracy={result.accuracy:.4f} | "
                    f"status={result.readiness_status} | "
                    f"seconds={result.train_seconds}"
                )
            elif result.status == "skipped":
                print(
                    f"RESULT: SKIPPED | "
                    f"dataset={result.dataset_name} | "
                    f"model={result.model_type}"
                )
            else:
                print(
                    f"RESULT: FAILED | "
                    f"dataset={result.dataset_name} | "
                    f"model={result.model_type} | "
                    f"error={result.error_message}"
                )

    promotion_info = promote_best_artifacts(results)

    if not KEEP_TEMP_RUN_ARTIFACTS:
        cleanup_temp_artifacts(results)

    json_path = save_json_results(results, promotion_info) if SAVE_JSON else None
    csv_path = save_csv_results(results) if SAVE_CSV else None

    print_table(results)
    print_top_summaries(results)
    print_promotion_info(promotion_info)

    print()
    print("#" * 100)
    print("COMPARISON FILES")
    print("#" * 100)
    print(f"JSON: {json_path if json_path else '--'}")
    print(f"CSV : {csv_path if csv_path else '--'}")
    print("#" * 100)

    print()
    print("If promotion succeeded, you can now test with:")
    print("  python -m app.single_digit_tester")
    print("  streamlit run game/brain_train_stroke_app.py")


if __name__ == "__main__":
    main()