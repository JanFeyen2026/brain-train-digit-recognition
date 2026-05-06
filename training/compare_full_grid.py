from __future__ import annotations

"""
Full Grid Dataset x Model x Config Comparison Runner

Run from project root:
    python -m training.compare_full_grid

This script loops over:
- datasets
- models
- target-size strategies
- augmentation configurations

It saves every candidate to a temp folder first. At the end, only the best
successful run is promoted to:
- model_artifacts/current/
- model_artifacts/best/
- old V1 compatibility paths:
    model_artifacts/digit_logistic_model.joblib
    model_artifacts/digit_scaler.joblib
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RUN_MODES_TO_TEST = [
    "baseline",
]

DATASETS_TO_TEST = [
    "sklearn_digits",
    "usps",
    "mnist",
]

MODEL_TYPES = [
    "logistic_regression",
    "mlp",
    "random_forest",
    "extra_trees",
    "svm",
]

TARGET_SIZE_BY_DATASET = {
    "sklearn_digits": 8,
    "usps": 16,
    "mnist": 28,
}

TARGET_SIZE_STRATEGIES = [
    {"name": "native", "use_native": True, "force_size": None},
    {"name": "forced_28", "use_native": False, "force_size": 28},
]

VOCAB_MODES = [
    "basic",
]

AUGMENTATION_CONFIGS = [
    {
        "name": "aug_off",
        "enabled": False,
        "mode": "random",
        "include_identity": True,
        "rotation_values": [-10.0, -5.0, 0.0, 5.0, 10.0],
        "x_shift_values": [-0.1, 0.0, 0.1],
        "y_shift_values": [-0.1, 0.0, 0.1],
        "scale_values": [0.9, 1.0, 1.1],
        "thickness_values": [0],
        "random_samples_per_image": 6,
    },
    {
        "name": "full_permutation",
        "enabled": True,
        "mode": "full",
        "include_identity": True,
        "rotation_values": [
            -10.0, -8.0, -6.0, -5.0, -4.0, -2.0, -1.0,
            0.0,
            1.0, 2.0, 4.0, 5.0, 6.0, 8.0, 10.0,
        ],
        "x_shift_values": [-0.1, -0.05, 0.0, 0.05, 0.1],
        "y_shift_values": [-0.1, -0.05, 0.0, 0.05, 0.1],
        "scale_values": [0.9, 0.95, 1.0, 1.05, 1.1],
        "thickness_values": [0],
        "random_samples_per_image": 6,
    },
]

# Format:
# ("run_mode", "dataset", "model", "target_strategy", "vocab", "augmentation_name")
# Use "*" as wildcard.
SKIP_COMBINATIONS: set[tuple[str, str, str, str, str, str]] = set()

MAX_RUNS: int | None = None

USE_TEMP_ARTIFACTS_FOR_EACH_RUN = True
KEEP_TEMP_RUN_ARTIFACTS = True
PROMOTE_BEST_TO_CURRENT = True
COPY_BEST_TO_LEGACY_PATHS = True

TEMP_ARTIFACT_SUBDIR = "compare_grid_temp"
COMPARISON_NAME = "compare_full_grid"
SAVE_JSON = True
SAVE_CSV = True

RUN_NOTES = [
    "Full grid comparison run from training/compare_full_grid.py.",
    "Testing all current datasets.",
    "Testing all current model types.",
    "Testing native and forced_28 target-size strategies.",
    "Testing aug_off and full_permutation augmentation.",
    "Each candidate saves to temp first.",
    "Only best successful candidate is promoted to current.",
]


# ============================================================
# RESULT STRUCTURE
# ============================================================

@dataclass
class GridResult:
    run_mode: str
    dataset_name: str
    model_type: str
    target_strategy: str
    target_image_size: int
    vocab_mode: str
    augmentation_name: str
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
# HELPERS
# ============================================================

def sanitize_name(text: str) -> str:
    return "".join(
        ch if ch.isalnum() or ch in {"_", "-", "."} else "_"
        for ch in str(text)
    )


def wildcard_match(value: str, pattern: str) -> bool:
    return pattern == "*" or value == pattern


def should_skip(
    run_mode: str,
    dataset_name: str,
    model_type: str,
    target_strategy: str,
    vocab_mode: str,
    augmentation_name: str,
) -> bool:
    for p_run, p_data, p_model, p_target, p_vocab, p_aug in SKIP_COMBINATIONS:
        if (
            wildcard_match(run_mode, p_run)
            and wildcard_match(dataset_name, p_data)
            and wildcard_match(model_type, p_model)
            and wildcard_match(target_strategy, p_target)
            and wildcard_match(vocab_mode, p_vocab)
            and wildcard_match(augmentation_name, p_aug)
        ):
            return True

    return False


def ensure_artifact_dirs() -> None:
    artifact_dir = PROJECT_ROOT / "model_artifacts"
    (artifact_dir / "current").mkdir(parents=True, exist_ok=True)
    (artifact_dir / "best").mkdir(parents=True, exist_ok=True)
    (artifact_dir / TEMP_ARTIFACT_SUBDIR).mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "reports").mkdir(parents=True, exist_ok=True)


def get_target_size(dataset_name: str, target_strategy: dict[str, Any]) -> int:
    if target_strategy["use_native"]:
        return TARGET_SIZE_BY_DATASET[dataset_name]

    force_size = target_strategy["force_size"]

    if force_size is None:
        raise ValueError("force_size cannot be None when use_native=False")

    return int(force_size)


def make_run_id(
    run_mode: str,
    dataset_name: str,
    model_type: str,
    target_strategy_name: str,
    target_size: int,
    vocab_mode: str,
    augmentation_name: str,
) -> str:
    return sanitize_name(
        f"{COMPARISON_NAME}_{run_mode}_"
        f"{dataset_name}_{target_strategy_name}_{target_size}x{target_size}_"
        f"{vocab_mode}_{model_type}_{augmentation_name}"
    )


def get_temp_artifact_names(run_id: str) -> tuple[str, str, str]:
    return (
        f"{TEMP_ARTIFACT_SUBDIR}/{run_id}/model.joblib",
        f"{TEMP_ARTIFACT_SUBDIR}/{run_id}/scaler.joblib",
        f"{TEMP_ARTIFACT_SUBDIR}/{run_id}/metadata.json",
    )


def get_temp_run_dir(run_id: str) -> Path:
    return PROJECT_ROOT / "model_artifacts" / TEMP_ARTIFACT_SUBDIR / run_id


# ============================================================
# TRAINER / ADAPTER BUILDERS
# ============================================================

def build_baseline_trainer(cfg):
    name = cfg.dataset_name.lower()

    if name == "mnist":
        return MNISTTrainer(cfg)

    if name == "sklearn_digits":
        return SklearnTrainer(cfg)

    if name == "usps":
        return USPSTrainer(cfg)

    raise ValueError(f"Unsupported dataset_name='{cfg.dataset_name}'")


def build_primary_adapter(dataset_name: str):
    name = dataset_name.lower()

    if name == "mnist":
        return MNISTDigitsAdapter()

    if name == "sklearn_digits":
        return SklearnDigitsAdapter()

    if name == "usps":
        return USPSDigitsAdapter()

    raise ValueError(f"Unsupported dataset_name='{dataset_name}'")


def build_trainer_for_run_mode(cfg, run_mode: str):
    if run_mode == "baseline":
        return build_baseline_trainer(cfg)

    if run_mode == "mixed_feedback":
        return AdapterMixedFeedbackTrainer(
            config=cfg,
            primary_adapter=build_primary_adapter(cfg.dataset_name),
            feedback_csv=cfg.custom_feedback_path,
        )

    raise ValueError(f"Unsupported run_mode='{run_mode}'")


# ============================================================
# CONFIG BUILDER
# ============================================================

def apply_augmentation_config(cfg, aug_cfg: dict[str, Any]) -> None:
    cfg.augmentation.enabled = bool(aug_cfg["enabled"])
    cfg.augmentation.mode = aug_cfg["mode"]
    cfg.augmentation.include_identity = bool(aug_cfg["include_identity"])
    cfg.augmentation.rotation_values = list(aug_cfg["rotation_values"])
    cfg.augmentation.x_shift_values = list(aug_cfg["x_shift_values"])
    cfg.augmentation.y_shift_values = list(aug_cfg["y_shift_values"])
    cfg.augmentation.scale_values = list(aug_cfg["scale_values"])
    cfg.augmentation.thickness_values = list(aug_cfg["thickness_values"])
    cfg.augmentation.random_samples_per_image = int(
        aug_cfg["random_samples_per_image"]
    )


def build_config_for_run(
    run_mode: str,
    dataset_name: str,
    model_type: str,
    target_strategy: dict[str, Any],
    vocab_mode: str,
    aug_cfg: dict[str, Any],
):
    cfg = get_default_training_config(PROJECT_ROOT)
    target_size = get_target_size(dataset_name, target_strategy)

    cfg.dataset_name = dataset_name
    cfg.target_image_size = target_size
    cfg.vocab_mode = vocab_mode
    cfg.model_type = model_type
    cfg.run_mode = run_mode

    apply_augmentation_config(cfg, aug_cfg)

    cfg.experiment_name = make_run_id(
        run_mode=run_mode,
        dataset_name=dataset_name,
        model_type=model_type,
        target_strategy_name=target_strategy["name"],
        target_size=target_size,
        vocab_mode=vocab_mode,
        augmentation_name=aug_cfg["name"],
    )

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
# CANDIDATES
# ============================================================

def build_candidates() -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []

    for run_mode in RUN_MODES_TO_TEST:
        for dataset_name in DATASETS_TO_TEST:
            for model_type in MODEL_TYPES:
                for target_strategy in TARGET_SIZE_STRATEGIES:
                    for vocab_mode in VOCAB_MODES:
                        for aug_cfg in AUGMENTATION_CONFIGS:
                            target_size = get_target_size(dataset_name, target_strategy)

                            experiment_name = make_run_id(
                                run_mode,
                                dataset_name,
                                model_type,
                                target_strategy["name"],
                                target_size,
                                vocab_mode,
                                aug_cfg["name"],
                            )

                            skip = should_skip(
                                run_mode,
                                dataset_name,
                                model_type,
                                target_strategy["name"],
                                vocab_mode,
                                aug_cfg["name"],
                            )

                            candidates.append(
                                {
                                    "run_mode": run_mode,
                                    "dataset_name": dataset_name,
                                    "model_type": model_type,
                                    "target_strategy": target_strategy,
                                    "vocab_mode": vocab_mode,
                                    "augmentation": aug_cfg,
                                    "target_size": target_size,
                                    "experiment_name": experiment_name,
                                    "skip": skip,
                                }
                            )

    if MAX_RUNS is not None:
        candidates = candidates[:MAX_RUNS]

    return candidates


# ============================================================
# RUN ONE
# ============================================================

def make_skipped_result(candidate: dict[str, Any]) -> GridResult:
    return GridResult(
        run_mode=candidate["run_mode"],
        dataset_name=candidate["dataset_name"],
        model_type=candidate["model_type"],
        target_strategy=candidate["target_strategy"]["name"],
        target_image_size=candidate["target_size"],
        vocab_mode=candidate["vocab_mode"],
        augmentation_name=candidate["augmentation"]["name"],
        augmentation_enabled=bool(candidate["augmentation"]["enabled"]),
        augmentation_mode=candidate["augmentation"]["mode"],
        status="skipped",
        accuracy=None,
        readiness_status=None,
        train_seconds=0.0,
        report_path=None,
        model_path=None,
        scaler_path=None,
        metadata_path=None,
        experiment_name=candidate["experiment_name"],
        error_message="Skipped by SKIP_COMBINATIONS.",
    )


def run_one_candidate(candidate: dict[str, Any]) -> GridResult:
    if candidate.get("skip", False):
        return make_skipped_result(candidate)

    print("\n" + "=" * 110)
    print(
        "RUNNING: "
        f"run_mode={candidate['run_mode']} | "
        f"dataset={candidate['dataset_name']} | "
        f"model={candidate['model_type']} | "
        f"target={candidate['target_strategy']['name']} | "
        f"vocab={candidate['vocab_mode']} | "
        f"aug={candidate['augmentation']['name']}"
    )
    print("=" * 110)

    start = time.time()

    try:
        cfg = build_config_for_run(
            candidate["run_mode"],
            candidate["dataset_name"],
            candidate["model_type"],
            candidate["target_strategy"],
            candidate["vocab_mode"],
            candidate["augmentation"],
        )

        print("Config:")
        print(f"  experiment    : {cfg.experiment_name}")
        print(f"  dataset       : {cfg.dataset_name}")
        print(f"  target size   : {cfg.target_image_size}x{cfg.target_image_size}")
        print(f"  model         : {cfg.model_type}")
        print(f"  aug enabled   : {cfg.augmentation.enabled}")
        print(f"  model path    : {cfg.current_model_path}")
        print(f"  scaler path   : {cfg.current_scaler_path}")
        print(f"  metadata path : {cfg.current_metadata_path}")

        trainer = build_trainer_for_run_mode(cfg, candidate["run_mode"])
        artifacts = trainer.train()

        for note in RUN_NOTES:
            artifacts.report.add_note(note)

        artifacts.report.add_note(f"grid experiment name: {cfg.experiment_name}")
        artifacts.report.add_note(
            f"grid target strategy: {candidate['target_strategy']['name']}"
        )
        artifacts.report.add_note(
            f"grid augmentation name: {candidate['augmentation']['name']}"
        )

        trainer.save_report(artifacts.report)

        elapsed = time.time() - start

        return GridResult(
            run_mode=candidate["run_mode"],
            dataset_name=cfg.dataset_name,
            model_type=cfg.model_type,
            target_strategy=candidate["target_strategy"]["name"],
            target_image_size=cfg.target_image_size,
            vocab_mode=cfg.vocab_mode,
            augmentation_name=candidate["augmentation"]["name"],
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
        )

    except Exception as exc:
        traceback.print_exc()
        elapsed = time.time() - start

        return GridResult(
            run_mode=candidate["run_mode"],
            dataset_name=candidate["dataset_name"],
            model_type=candidate["model_type"],
            target_strategy=candidate["target_strategy"]["name"],
            target_image_size=candidate["target_size"],
            vocab_mode=candidate["vocab_mode"],
            augmentation_name=candidate["augmentation"]["name"],
            augmentation_enabled=bool(candidate["augmentation"]["enabled"]),
            augmentation_mode=candidate["augmentation"]["mode"],
            status="failed",
            accuracy=None,
            readiness_status=None,
            train_seconds=round(elapsed, 2),
            report_path=None,
            model_path=None,
            scaler_path=None,
            metadata_path=None,
            experiment_name=candidate["experiment_name"],
            error_message=str(exc),
        )


# ============================================================
# SUMMARIES / PROMOTION
# ============================================================

def get_successful(results: list[GridResult]) -> list[GridResult]:
    return [r for r in results if r.status == "success" and r.accuracy is not None]


def sort_successful(results: list[GridResult]) -> list[GridResult]:
    return sorted(
        get_successful(results),
        key=lambda r: (r.accuracy or -1, -r.train_seconds),
        reverse=True,
    )


def get_best_result(results: list[GridResult]) -> GridResult | None:
    sorted_results = sort_successful(results)
    return sorted_results[0] if sorted_results else None


def get_top_n(results: list[GridResult], n: int = 10) -> list[dict]:
    return [asdict(r) for r in sort_successful(results)[:n]]


def get_best_per_dataset(results: list[GridResult]) -> list[dict]:
    best: dict[str, GridResult] = {}

    for result in sort_successful(results):
        if result.dataset_name not in best:
            best[result.dataset_name] = result

    return [asdict(v) for v in best.values()]


def results_to_sorted_dicts(results: list[GridResult]) -> list[dict]:
    return sorted(
        [asdict(r) for r in results],
        key=lambda row: (
            row["status"] == "success",
            row["accuracy"] if row["accuracy"] is not None else -1,
            -row["train_seconds"],
        ),
        reverse=True,
    )


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def write_best_metadata(
    best: GridResult,
    best_model_path: Path,
    best_scaler_path: Path,
    best_metadata_path: Path,
    current_model_path: Path | None,
    current_scaler_path: Path | None,
    current_metadata_path: Path | None,
) -> None:
    payload = {
        "selected_as_best": True,
        "selection_rule": "highest validation accuracy among successful full-grid comparison runs",
        "best_result": asdict(best),
        "best_model_path": str(best_model_path),
        "best_scaler_path": str(best_scaler_path),
        "best_metadata_path": str(best_metadata_path),
        "current_model_path": str(current_model_path) if current_model_path else None,
        "current_scaler_path": str(current_scaler_path) if current_scaler_path else None,
        "current_metadata_path": str(current_metadata_path) if current_metadata_path else None,
    }

    best_metadata_path.parent.mkdir(parents=True, exist_ok=True)

    with best_metadata_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)


def promote_best_artifacts(results: list[GridResult]) -> dict:
    best = get_best_result(results)

    if best is None:
        return {"promoted": False, "reason": "No successful result found."}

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
        copy_file(source_model, artifact_dir / "digit_logistic_model.joblib")
        copy_file(source_scaler, artifact_dir / "digit_scaler.joblib")

    write_best_metadata(
        best,
        best_model_path,
        best_scaler_path,
        best_metadata_path,
        current_model_path,
        current_scaler_path,
        current_metadata_path,
    )

    if PROMOTE_BEST_TO_CURRENT and current_metadata_path is not None:
        copy_file(best_metadata_path, current_metadata_path)

    return {
        "promoted": True,
        "best_result": asdict(best),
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


def cleanup_temp_artifacts(results: list[GridResult]) -> None:
    if KEEP_TEMP_RUN_ARTIFACTS:
        return

    for result in results:
        run_dir = get_temp_run_dir(result.experiment_name)

        if run_dir.exists():
            shutil.rmtree(run_dir)


# ============================================================
# SAVE / PRINT
# ============================================================

def save_json_results(results: list[GridResult], promotion_info: dict) -> Path:
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    out_path = reports_dir / f"{COMPARISON_NAME}_results.json"

    payload = {
        "comparison_name": COMPARISON_NAME,
        "run_modes_to_test": RUN_MODES_TO_TEST,
        "datasets_to_test": DATASETS_TO_TEST,
        "model_types": MODEL_TYPES,
        "target_size_strategies": TARGET_SIZE_STRATEGIES,
        "vocab_modes": VOCAB_MODES,
        "augmentation_configs": AUGMENTATION_CONFIGS,
        "skip_combinations": [list(x) for x in SKIP_COMBINATIONS],
        "max_runs": MAX_RUNS,
        "promotion_info": promotion_info,
        "results": [asdict(r) for r in results],
        "results_sorted": results_to_sorted_dicts(results),
        "top_10": get_top_n(results, n=10),
        "best_per_dataset": get_best_per_dataset(results),
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)

    return out_path


def save_csv_results(results: list[GridResult]) -> Path:
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    out_path = reports_dir / f"{COMPARISON_NAME}_results.csv"
    rows = results_to_sorted_dicts(results)

    if rows:
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return out_path


def print_table(results: list[GridResult]) -> None:
    rows = results_to_sorted_dicts(results)

    print("\n" + "#" * 120)
    print("SORTED RESULTS")
    print("#" * 120)
    print(
        f"{'RUN':<10} {'DATASET':<16} {'MODEL':<20} {'TARGET':<10} "
        f"{'AUG':<16} {'ACC':<10} {'READY':<18} {'SEC':<8} {'STATUS':<10}"
    )
    print("-" * 120)

    for row in rows:
        acc = f"{row['accuracy']:.4f}" if row["accuracy"] is not None else "--"

        print(
            f"{row['run_mode']:<10} "
            f"{row['dataset_name']:<16} "
            f"{row['model_type']:<20} "
            f"{row['target_strategy']:<10} "
            f"{row['augmentation_name']:<16} "
            f"{acc:<10} "
            f"{(row['readiness_status'] or '--'):<18} "
            f"{row['train_seconds']:<8} "
            f"{row['status']:<10}"
        )


def print_top_summaries(results: list[GridResult]) -> None:
    print("\n" + "#" * 120)
    print("TOP 10 BEST RUNS")
    print("#" * 120)

    top_10 = get_top_n(results, n=10)

    if not top_10:
        print("No successful runs.")

    for idx, row in enumerate(top_10, start=1):
        print(
            f"{idx}. {row['run_mode']} | {row['dataset_name']} | "
            f"{row['model_type']} | {row['target_strategy']} | "
            f"{row['augmentation_name']} | acc={row['accuracy']:.4f} | "
            f"{row['readiness_status']} | {row['train_seconds']} sec"
        )

    print("\n" + "#" * 120)
    print("BEST PER DATASET")
    print("#" * 120)

    best_per_dataset = get_best_per_dataset(results)

    if not best_per_dataset:
        print("No successful dataset results.")

    for row in best_per_dataset:
        print(
            f"- {row['dataset_name']}: {row['model_type']} | "
            f"{row['target_strategy']} | {row['augmentation_name']} | "
            f"acc={row['accuracy']:.4f}"
        )

    failed = [r for r in results if r.status == "failed"]

    if failed:
        print("\n" + "#" * 120)
        print("FAILED RUNS")
        print("#" * 120)

        for r in failed:
            print(
                f"- {r.run_mode} | {r.dataset_name} | {r.model_type} | "
                f"{r.target_strategy} | {r.augmentation_name} | {r.error_message}"
            )


def print_promotion_info(promotion_info: dict) -> None:
    print("\n" + "#" * 120)
    print("BEST ARTIFACT PROMOTION")
    print("#" * 120)

    if not promotion_info.get("promoted"):
        print("Promoted: No")
        print("Reason:", promotion_info.get("reason"))
        return

    best = promotion_info["best_result"]

    print("Promoted: Yes")
    print(f"Best run mode      : {best['run_mode']}")
    print(f"Best dataset       : {best['dataset_name']}")
    print(f"Best model         : {best['model_type']}")
    print(
        f"Best target        : {best['target_strategy']} "
        f"({best['target_image_size']}x{best['target_image_size']})"
    )
    print(f"Best augmentation  : {best['augmentation_name']}")
    print(f"Best accuracy      : {best['accuracy']:.4f}")
    print(f"Current model path : {promotion_info.get('current_model_path')}")
    print(f"Current scaler path: {promotion_info.get('current_scaler_path')}")
    print(f"Legacy model path  : {promotion_info.get('legacy_model_path')}")
    print(f"Legacy scaler path : {promotion_info.get('legacy_scaler_path')}")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    ensure_artifact_dirs()
    candidates = build_candidates()

    print("\n" + "#" * 120)
    print("STARTING FULL GRID COMPARISON")
    print("#" * 120)
    print(f"Project root          : {PROJECT_ROOT}")
    print(f"Run modes             : {RUN_MODES_TO_TEST}")
    print(f"Datasets              : {DATASETS_TO_TEST}")
    print(f"Models                : {MODEL_TYPES}")
    print(f"Target strategies     : {[x['name'] for x in TARGET_SIZE_STRATEGIES]}")
    print(f"Vocab modes           : {VOCAB_MODES}")
    print(f"Augmentation configs  : {[x['name'] for x in AUGMENTATION_CONFIGS]}")
    print(f"Temp artifacts        : {USE_TEMP_ARTIFACTS_FOR_EACH_RUN}")
    print(f"Promote best current  : {PROMOTE_BEST_TO_CURRENT}")
    print(f"Total candidates      : {len(candidates)}")
    print("#" * 120)

    results: list[GridResult] = []

    for idx, candidate in enumerate(candidates, start=1):
        print(f"\n[{idx}/{len(candidates)}] {candidate['experiment_name']}")

        result = run_one_candidate(candidate)
        results.append(result)

        if result.status == "success":
            print(
                f"RESULT: SUCCESS | acc={result.accuracy:.4f} | "
                f"status={result.readiness_status} | seconds={result.train_seconds}"
            )
        elif result.status == "skipped":
            print("RESULT: SKIPPED")
        else:
            print(f"RESULT: FAILED | error={result.error_message}")

    promotion_info = promote_best_artifacts(results)

    if not KEEP_TEMP_RUN_ARTIFACTS:
        cleanup_temp_artifacts(results)

    json_path = save_json_results(results, promotion_info) if SAVE_JSON else None
    csv_path = save_csv_results(results) if SAVE_CSV else None

    print_table(results)
    print_top_summaries(results)
    print_promotion_info(promotion_info)

    print("\n" + "#" * 120)
    print("COMPARISON FILES")
    print("#" * 120)
    print(f"JSON: {json_path if json_path else '--'}")
    print(f"CSV : {csv_path if csv_path else '--'}")
    print("#" * 120)

    print("\nIf promotion succeeded, test with:")
    print("  python -m app.single_digit_tester")
    print("  streamlit run game/brain_train_stroke_app.py")


if __name__ == "__main__":
    main()