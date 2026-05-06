from __future__ import annotations

"""
Preset Sequence Runner

Run from project root:
    python -m training.run_preset_sequence

Purpose:
- Runs several grid presets in order.
- Each preset promotes its own best model when it finishes.
- If a later preset fails, the earlier promoted model still exists in:
    model_artifacts/current/
    model_artifacts/best/
    model_artifacts/digit_logistic_model.joblib
    model_artifacts/digit_scaler.joblib

This is safer for overnight/background use because the small/safer presets run first.
"""

from pathlib import Path
import json
import time
import traceback

import training.compare_full_grid_presets as preset_runner


# ============================================================
# SEQUENCE CONFIGURATION
# ============================================================
# Edit this list to choose the order.
#
# Recommended safe order:
# 1. single_best
# 2. focused_mnist_models
# 3. mnist_light_aug
# 4. dataset_no_aug
# 5. sane_big_permutation
#
# Do NOT include danger_full_permutation unless you truly want the risky one.
# ============================================================

PRESET_SEQUENCE = [
    "single_best",
    "focused_mnist_models",
    "mnist_light_aug",
    "dataset_no_aug",
    "sane_big_permutation",
    # "danger_full_permutation",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
SEQUENCE_SUMMARY_PATH = REPORTS_DIR / "preset_sequence_summary.json"


# ============================================================
# RUNNER
# ============================================================

def run_one_preset(preset_name: str) -> dict:
    """
    Run one preset.

    If it raises a Python exception, record the failure and continue.
    """
    print()
    print("#" * 120)
    print(f"STARTING PRESET: {preset_name}")
    print("#" * 120)

    start = time.time()

    try:
        preset_runner.apply_preset_to_grid(preset_name)
        preset_runner.grid.main()

        elapsed = round(time.time() - start, 2)

        print()
        print("#" * 120)
        print(f"PRESET COMPLETE: {preset_name}")
        print(f"SECONDS: {elapsed}")
        print("#" * 120)

        return {
            "preset": preset_name,
            "status": "success",
            "seconds": elapsed,
            "error": None,
        }

    except Exception as exc:
        elapsed = round(time.time() - start, 2)
        traceback.print_exc()

        print()
        print("#" * 120)
        print(f"PRESET FAILED: {preset_name}")
        print(f"SECONDS: {elapsed}")
        print(f"ERROR: {exc}")
        print("#" * 120)

        return {
            "preset": preset_name,
            "status": "failed",
            "seconds": elapsed,
            "error": str(exc),
        }


def save_sequence_summary(results: list[dict]) -> None:
    """
    Save a summary of the preset sequence.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "preset_sequence": PRESET_SEQUENCE,
        "results": results,
        "note": (
            "Each preset promotes its best successful model when it finishes. "
            "If a later preset fails, the last successfully promoted model should remain current."
        ),
    }

    with SEQUENCE_SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)

    print()
    print("#" * 120)
    print("PRESET SEQUENCE SUMMARY SAVED")
    print("#" * 120)
    print(SEQUENCE_SUMMARY_PATH)


def main() -> None:
    print()
    print("#" * 120)
    print("STARTING PRESET SEQUENCE")
    print("#" * 120)
    print("Project root:", PROJECT_ROOT)
    print("Preset sequence:", PRESET_SEQUENCE)
    print("#" * 120)

    results: list[dict] = []

    for idx, preset_name in enumerate(PRESET_SEQUENCE, start=1):
        print()
        print(f"[{idx}/{len(PRESET_SEQUENCE)}] {preset_name}")

        result = run_one_preset(preset_name)
        results.append(result)
        save_sequence_summary(results)

        # Continue after normal Python failures.
        # If the entire Python process is killed by Windows/RAM, this script stops,
        # but any earlier successfully promoted model remains saved.

    print()
    print("#" * 120)
    print("ALL PRESETS ATTEMPTED")
    print("#" * 120)

    for result in results:
        print(
            f"{result['preset']:<24} "
            f"{result['status']:<10} "
            f"{result['seconds']} sec"
        )

    print()
    print("Current promoted model should be whatever the last successful preset selected.")
    print("Test with:")
    print("  python -m app.single_digit_tester")
    print("  streamlit run game/brain_train_stroke_app.py")


if __name__ == "__main__":
    main()
