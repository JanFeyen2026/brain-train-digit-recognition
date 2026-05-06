from __future__ import annotations

"""
Write a human-readable summary of current/best Brain Train model weights.

Run from project root:

    python utilities/write_weights_summary.py

Outputs:
    recognition/model_artifacts/WEIGHTS_SUMMARY.txt

Archives:
    recognition/model_artifacts/weight_summaries/
        weights_summary_001_May_05_2026_07-22-11.txt
        weights_summary_002_May_05_2026_08-10-04.txt
"""

import json
import math
from datetime import datetime
from pathlib import Path

import joblib


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_ROOT = PROJECT_ROOT / "recognition" / "model_artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"

CURRENT_DIR = ARTIFACT_ROOT / "current"
BEST_DIR = ARTIFACT_ROOT / "best"

LIVE_SUMMARY_PATH = ARTIFACT_ROOT / "WEIGHTS_SUMMARY.txt"
ARCHIVE_DIR = ARTIFACT_ROOT / "weight_summaries"


IMPORTANT_KNOWN_RESULTS = [
    {
        "rank": 1,
        "name": "sklearn_digits + SVM + 8x8 + full_permutation",
        "accuracy": "≈ 0.9972",
        "role": "Highest benchmark score observed; slower/heavier, not necessarily best game behavior.",
    },
    {
        "rank": 2,
        "name": "MNIST + MLP + 28x28 + aug_off",
        "accuracy": "≈ 0.9739",
        "role": "Best practical 28x28 handwriting route observed.",
    },
    {
        "rank": 3,
        "name": "sklearn_digits + LogisticRegression + 8x8 + aug_off",
        "accuracy": "≈ 0.9722",
        "role": "Fast/simple demo candidate; currently useful but can over-favor 4 on crude strokes.",
    },
    {
        "rank": 4,
        "name": "MNIST + USPS + sklearn_digits + MLP + 28x28",
        "accuracy": "≈ 0.9595",
        "role": "Combined dataset experiment; worked but did not beat MNIST-only MLP.",
    },
]


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def safe_rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except Exception:
        return str(path)


def get_next_archive_number() -> int:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    existing = sorted(ARCHIVE_DIR.glob("weights_summary_*.txt"))

    max_num = 0
    for path in existing:
        # Expected: weights_summary_001_May_05_2026_07-22-11.txt
        parts = path.stem.split("_")
        if len(parts) >= 3:
            maybe_num = parts[2]
            if maybe_num.isdigit():
                max_num = max(max_num, int(maybe_num))

    return max_num + 1


def build_archive_path(now: datetime) -> Path:
    run_number = get_next_archive_number()
    stamp = now.strftime("%b_%d_%Y_%H-%M-%S")
    filename = f"weights_summary_{run_number:03d}_{stamp}.txt"
    return ARCHIVE_DIR / filename


def artifact_info(folder: Path) -> dict:
    model_path = folder / "model.joblib"
    scaler_path = folder / "scaler.joblib"
    metadata_path = folder / "metadata.json"

    info = {
        "folder": folder,
        "model_path": model_path,
        "scaler_path": scaler_path,
        "metadata_path": metadata_path,
        "model_exists": model_path.exists(),
        "scaler_exists": scaler_path.exists(),
        "metadata_exists": metadata_path.exists(),
        "model_type": "MISSING",
        "feature_count": "MISSING",
        "target_size": "MISSING",
        "metadata": read_json(metadata_path),
    }

    if model_path.exists():
        try:
            model = joblib.load(model_path)
            info["model_type"] = type(model).__name__
        except Exception as exc:
            info["model_type"] = f"ERROR LOADING MODEL: {exc}"

    if scaler_path.exists():
        try:
            scaler = joblib.load(scaler_path)
            n_features = getattr(scaler, "n_features_in_", None)
            info["feature_count"] = n_features

            if n_features is not None:
                root = int(math.sqrt(n_features))
                if root * root == n_features:
                    info["target_size"] = f"{root}x{root}"
                else:
                    info["target_size"] = "not square"
        except Exception as exc:
            info["feature_count"] = f"ERROR LOADING SCALER: {exc}"

    return info


def format_metadata(metadata: dict) -> list[str]:
    if not metadata:
        return ["metadata: missing or unreadable"]

    lines: list[str] = []

    top_fields = [
        "selected_as_best",
        "selection_rule",
        "experiment_name",
        "candidate_name",
        "run_mode",
        "dataset_name",
        "datasets_included",
        "model_type",
        "target_strategy",
        "target_image_size",
        "vocab_mode",
        "augmentation_name",
        "augmentation_enabled",
        "augmentation_mode",
        "validation_accuracy",
        "accuracy",
        "readiness_status",
        "train_seconds",
        "report_path",
    ]

    for key in top_fields:
        if key in metadata:
            lines.append(f"{key}: {metadata[key]}")

    best_result = metadata.get("best_result")
    if isinstance(best_result, dict):
        lines.append("")
        lines.append("best_result:")
        for key in top_fields:
            if key in best_result:
                lines.append(f"  {key}: {best_result[key]}")

    if not lines:
        lines.append("metadata exists, but no known summary fields were found.")

    return lines


def latest_reports(limit: int = 15) -> list[Path]:
    if not REPORTS_DIR.exists():
        return []

    report_files: list[Path] = []
    for pattern in ["*.txt", "*.csv", "*.json"]:
        report_files.extend(REPORTS_DIR.glob(pattern))

    return sorted(report_files, key=lambda p: p.stat().st_mtime, reverse=True)[:limit]


def section(title: str) -> list[str]:
    return [
        "",
        "=" * 100,
        title,
        "=" * 100,
    ]


def artifact_block(title: str, info: dict) -> list[str]:
    lines = section(title)

    lines.extend(
        [
            f"folder exists       : {info['folder'].exists()}",
            f"model exists        : {info['model_exists']}",
            f"scaler exists       : {info['scaler_exists']}",
            f"metadata exists     : {info['metadata_exists']}",
            f"model type          : {info['model_type']}",
            f"feature count       : {info['feature_count']}",
            f"target image size   : {info['target_size']}",
            f"model path          : {safe_rel(info['model_path'])}",
            f"scaler path         : {safe_rel(info['scaler_path'])}",
            f"metadata path       : {safe_rel(info['metadata_path'])}",
            "",
            "[ metadata summary ]",
        ]
    )

    lines.extend(format_metadata(info["metadata"]))

    return lines


def build_summary_text(now: datetime, live_path: Path, archive_path: Path) -> str:
    current = artifact_info(CURRENT_DIR)
    best = artifact_info(BEST_DIR)

    lines: list[str] = []

    lines.extend(
        [
            "=" * 100,
            "BRAIN TRAIN WEIGHTS SUMMARY",
            "=" * 100,
            f"created at          : {now.strftime('%Y-%m-%d %H:%M:%S')}",
            f"project root        : {PROJECT_ROOT}",
            f"artifact root       : {ARTIFACT_ROOT}",
            f"live summary path   : {live_path}",
            f"archive copy path   : {archive_path}",
        ]
    )

    lines.extend(artifact_block("CURRENT ACTIVE WEIGHTS", current))
    lines.extend(artifact_block("BEST PROMOTED WEIGHTS", best))

    lines.extend(section("IMPORTANT KNOWN RESULTS"))
    lines.append("These are manually tracked from observed project runs.")
    lines.append("They are included because not every historical best was promoted at the same time.")
    lines.append("")

    for item in IMPORTANT_KNOWN_RESULTS:
        lines.append(f"{item['rank']}. {item['name']}")
        lines.append(f"   accuracy : {item['accuracy']}")
        lines.append(f"   role     : {item['role']}")
        lines.append("")

    lines.extend(section("LATEST REPORT FILES"))

    reports = latest_reports()
    if not reports:
        lines.append("No report files found.")
    else:
        for path in reports:
            lines.append(f"- {safe_rel(path)}")

    lines.extend(section("NOTES"))
    lines.extend(
        [
            "current/ is the active model used by the tester and game.",
            "best/ is the last promoted best model.",
            "weight_summaries/ stores dated historical snapshots of this summary.",
            "WEIGHTS_SUMMARY.txt is overwritten every time this utility runs.",
            "If you manually copy weights into current/ or best/, rerun this utility.",
            "",
            "Recommended interpretation:",
            "- highest benchmark score is not always the best live game model.",
            "- 8x8 models are fast but can be crude with real handwriting.",
            "- 28x28 MNIST MLP is the better long-term handwriting direction.",
        ]
    )

    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    now = datetime.now()

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)

    archive_path = build_archive_path(now)
    text = build_summary_text(now, LIVE_SUMMARY_PATH, archive_path)

    # Update live summary.
    LIVE_SUMMARY_PATH.write_text(text, encoding="utf-8")

    # Preserve dated/numbered snapshot.
    archive_path.write_text(text, encoding="utf-8")

    print("=" * 100)
    print("WEIGHTS SUMMARY WRITTEN")
    print("=" * 100)
    print("Live summary:")
    print(f"  {LIVE_SUMMARY_PATH}")
    print()
    print("Archived copy:")
    print(f"  {archive_path}")
    print("=" * 100)


if __name__ == "__main__":
    main()