from __future__ import annotations

"""
Serial search runner for the handwriting ML pipeline.

Goal:
- run many training configurations one after another
- keep target resolution fixed at 28x28
- keep augmentation mode fixed at full permutation
- vary other knobs
- track the best-performing configuration
- print simple string summaries during the run
- save a winner summary at the end

Notes:
- this script runs SERIALly, not in parallel
- "best" is based on baseline validation accuracy
- it assumes the existing trainer/repository logic archives prior artifacts
- if a new run beats the previous best, its artifacts become the best current winner
"""

import itertools
import json
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from recognition.core.config import get_default_config
from training.mnist_trainer import MNISTTrainer


# =========================================================
# DATA STRUCTURES
# =========================================================

@dataclass
class SearchSpec:
    """
    One concrete training configuration.
    """
    experiment_name: str
    dataset_name: str = "mnist"
    target_image_size: int = 28
    vocab_mode: str = "basic"

    augmentation_enabled: bool = True
    augmentation_mode: str = "full"
    augmentation_include_identity: bool = True

    rotation_values: list[float] | None = None
    x_shift_values: list[float] | None = None
    y_shift_values: list[float] | None = None
    scale_values: list[float] | None = None
    thickness_values: list[int] | None = None

    notes: list[str] | None = None


@dataclass
class SearchResult:
    """
    One completed run result.
    """
    experiment_name: str
    status: str
    baseline_accuracy: float | None
    baseline_status: str | None
    report_path: str | None
    config_summary: dict[str, Any]
    error_message: str | None = None


# =========================================================
# SEARCH SPACE
# =========================================================

def build_search_space() -> list[SearchSpec]:
    """
    Build the serial search list.

    Resolution is fixed at 28x28.
    Augmentation mode is fixed at full permutation.
    We vary the transform value sets.
    """
    rotation_options = [
        [-10.0, -5.0, 0.0, 5.0, 10.0],
        [-8.0, -4.0, 0.0, 4.0, 8.0],
        [-12.0, -6.0, 0.0, 6.0, 12.0],
    ]

    shift_options = [
        [-0.1, 0.0, 0.1],
        [-0.08, 0.0, 0.08],
    ]

    scale_options = [
        [0.9, 1.0, 1.1],
        [0.92, 1.0, 1.08],
    ]

    thickness_options = [
        [0],
        [-1, 0, 1],
    ]

    include_identity_options = [True]

    specs: list[SearchSpec] = []

    for i, (rot, shift, scale, thick, include_identity) in enumerate(
        itertools.product(
            rotation_options,
            shift_options,
            scale_options,
            thickness_options,
            include_identity_options,
        ),
        start=1,
    ):
        specs.append(
            SearchSpec(
                experiment_name=f"mnist28_fullperm_run_{i:03d}",
                dataset_name="mnist",
                target_image_size=28,
                vocab_mode="basic",
                augmentation_enabled=True,
                augmentation_mode="full",
                augmentation_include_identity=include_identity,
                rotation_values=rot,
                x_shift_values=shift,
                y_shift_values=shift,
                scale_values=scale,
                thickness_values=thick,
                notes=[
                    "Serial search run.",
                    "Resolution fixed at 28x28.",
                    "Augmentation mode fixed at full permutation.",
                ],
            )
        )

    return specs


# =========================================================
# CONFIG + TRAINER HELPERS
# =========================================================

def apply_spec_to_config(cfg, spec: SearchSpec) -> None:
    """
    Apply one search spec onto a fresh config object.
    """
    cfg.dataset_name = spec.dataset_name
    cfg.target_image_size = spec.target_image_size
    cfg.vocab_mode = spec.vocab_mode

    cfg.augmentation.enabled = spec.augmentation_enabled
    cfg.augmentation.mode = spec.augmentation_mode
    cfg.augmentation.include_identity = spec.augmentation_include_identity
    cfg.augmentation.rotation_values = list(spec.rotation_values or [])
    cfg.augmentation.x_shift_values = list(spec.x_shift_values or [])
    cfg.augmentation.y_shift_values = list(spec.y_shift_values or [])
    cfg.augmentation.scale_values = list(spec.scale_values or [])
    cfg.augmentation.thickness_values = list(spec.thickness_values or [0])


def build_trainer(cfg):
    """
    For this search script we intentionally lock to MNIST baseline.
    """
    if cfg.dataset_name != "mnist":
        raise ValueError("This search script is currently locked to dataset_name='mnist'.")
    return MNISTTrainer(cfg)


def config_summary_dict(spec: SearchSpec) -> dict[str, Any]:
    """
    Compact config summary for printing and JSON saving.
    """
    return {
        "dataset_name": spec.dataset_name,
        "target_image_size": spec.target_image_size,
        "vocab_mode": spec.vocab_mode,
        "augmentation_enabled": spec.augmentation_enabled,
        "augmentation_mode": spec.augmentation_mode,
        "augmentation_include_identity": spec.augmentation_include_identity,
        "rotation_values": spec.rotation_values,
        "x_shift_values": spec.x_shift_values,
        "y_shift_values": spec.y_shift_values,
        "scale_values": spec.scale_values,
        "thickness_values": spec.thickness_values,
    }


# =========================================================
# RUN ONE
# =========================================================

def run_one(project_root: Path, spec: SearchSpec) -> SearchResult:
    """
    Run one serial experiment.
    """
    cfg = get_default_config(project_root=project_root)
    apply_spec_to_config(cfg, spec)

    trainer = build_trainer(cfg)

    print()
    print("=" * 88)
    print(f"RUNNING: {spec.experiment_name}")
    print("=" * 88)
    print(f"dataset            : {cfg.dataset_name}")
    print(f"target size        : {cfg.target_image_size}")
    print(f"vocab mode         : {cfg.vocab_mode}")
    print(f"augmentation       : {cfg.augmentation.enabled}")
    print(f"augmentation mode  : {cfg.augmentation.mode}")
    print(f"include identity   : {cfg.augmentation.include_identity}")
    print(f"rotation values    : {cfg.augmentation.rotation_values}")
    print(f"x shift values     : {cfg.augmentation.x_shift_values}")
    print(f"y shift values     : {cfg.augmentation.y_shift_values}")
    print(f"scale values       : {cfg.augmentation.scale_values}")
    print(f"thickness values   : {cfg.augmentation.thickness_values}")
    print(f"full grid size     : {cfg.augmentation.transform_grid_size}")
    print("=" * 88)

    try:
        artifacts = trainer.train()
        report = artifacts.report

        if spec.notes:
            for note in spec.notes:
                report.add_note(note)
            trainer.save_report(report)

        return SearchResult(
            experiment_name=spec.experiment_name,
            status="success",
            baseline_accuracy=report.baseline_accuracy,
            baseline_status=report.baseline_status,
            report_path=str(artifacts.report_path),
            config_summary=config_summary_dict(spec),
            error_message=None,
        )

    except Exception as exc:
        traceback.print_exc()

        return SearchResult(
            experiment_name=spec.experiment_name,
            status="failed",
            baseline_accuracy=None,
            baseline_status=None,
            report_path=None,
            config_summary=config_summary_dict(spec),
            error_message=str(exc),
        )


# =========================================================
# SUMMARY HELPERS
# =========================================================

def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)


def result_sort_key(result: SearchResult) -> float:
    """
    Failed runs sort below all successful runs.
    """
    if result.status != "success" or result.baseline_accuracy is None:
        return float("-inf")
    return float(result.baseline_accuracy)


# =========================================================
# MAIN
# =========================================================

def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    best_json_path = reports_dir / "best_model_summary.json"
    all_runs_json_path = reports_dir / "all_search_runs.json"

    specs = build_search_space()

    print()
    print("#" * 96)
    print("STARTING SERIAL BEST-MODEL SEARCH")
    print("#" * 96)
    print(f"Project root         : {project_root}")
    print(f"Total configurations : {len(specs)}")
    print("Search policy        : keep best run by baseline validation accuracy")
    print("Fixed dataset        : mnist")
    print("Fixed target size    : 28x28")
    print("Fixed aug mode       : full permutation")
    print("#" * 96)

    best_result: SearchResult | None = None
    all_results: list[dict[str, Any]] = []

    for idx, spec in enumerate(specs, start=1):
        print()
        print(f"[{idx}/{len(specs)}] {spec.experiment_name}")

        result = run_one(project_root, spec)
        all_results.append(asdict(result))

        if result.status == "success":
            print(f"RESULT: success | acc={result.baseline_accuracy:.6f} | status={result.baseline_status}")
        else:
            print(f"RESULT: failed | error={result.error_message}")

        if best_result is None or result_sort_key(result) > result_sort_key(best_result):
            best_result = result

            print()
            print(">>> NEW BEST FOUND <<<")
            if result.baseline_accuracy is not None:
                print(f"best accuracy   : {result.baseline_accuracy:.6f}")
            print(f"best experiment : {result.experiment_name}")
            print(f"best report     : {result.report_path}")

            save_json(
                best_json_path,
                {
                    "best_result": asdict(best_result),
                },
            )

        save_json(
            all_runs_json_path,
            {
                "results": all_results,
            },
        )

    print()
    print("#" * 96)
    print("SEARCH COMPLETE")
    print("#" * 96)

    if best_result is None:
        print("No runs completed.")
        return

    print("BEST RESULT SUMMARY")
    print("-" * 96)
    print(f"experiment name : {best_result.experiment_name}")
    print(f"status          : {best_result.status}")
    print(f"accuracy        : {best_result.baseline_accuracy}")
    print(f"baseline status : {best_result.baseline_status}")
    print(f"report path     : {best_result.report_path}")
    print("config          :")
    for k, v in best_result.config_summary.items():
        print(f"  - {k}: {v}")
    print("-" * 96)
    print(f"Winner JSON     : {best_json_path}")
    print(f"All runs JSON   : {all_runs_json_path}")
    print("#" * 96)


if __name__ == "__main__":
    main()