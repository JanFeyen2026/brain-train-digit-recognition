from __future__ import annotations

"""
Preset launcher for training.compare_full_grid.

Run from project root:
    python -m training.compare_full_grid_presets

This file does NOT duplicate the big grid engine.
It imports training.compare_full_grid, sets the active preset/config values,
then calls grid.main().

To change the run:
    change ACTIVE_PRESET below.
"""

from typing import Any

import training.compare_full_grid as grid


# ============================================================
# ACTIVE PRESET
# ============================================================
# Options:
#   "single_best"
#   "focused_mnist_models"
#   "mnist_light_aug"
#   "dataset_no_aug"
#   "sane_big_permutation"
#   "danger_full_permutation"
#
# Recommended:
#   ACTIVE_PRESET = "focused_mnist_models"
# ============================================================

ACTIVE_PRESET = "focused_mnist_models"


# ============================================================
# REUSABLE AUGMENTATION BLOCKS
# ============================================================

AUG_OFF: dict[str, Any] = {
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
}

RANDOM_LIGHT: dict[str, Any] = {
    "name": "random_light",
    "enabled": True,
    "mode": "random",
    "include_identity": True,
    "rotation_values": [-5.0, 0.0, 5.0],
    "x_shift_values": [-0.05, 0.0, 0.05],
    "y_shift_values": [-0.05, 0.0, 0.05],
    "scale_values": [0.95, 1.0, 1.05],
    "thickness_values": [0],
    "random_samples_per_image": 2,
}

FULL_PERMUTATION: dict[str, Any] = {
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
}


# ============================================================
# REUSABLE TARGET STRATEGIES
# ============================================================

NATIVE_TARGET = {"name": "native", "use_native": True, "force_size": None}
FORCED_8 = {"name": "forced_8", "use_native": False, "force_size": 8}
FORCED_16 = {"name": "forced_16", "use_native": False, "force_size": 16}
FORCED_28 = {"name": "forced_28", "use_native": False, "force_size": 28}


# ============================================================
# PRESETS
# ============================================================

def get_preset(name: str) -> dict[str, Any]:
    if name == "single_best":
        return {
            "description": "One likely-best production run: MNIST 28x28 MLP no augmentation.",
            "run_modes": ["baseline"],
            "datasets": ["mnist"],
            "models": ["mlp"],
            "target_strategies": [NATIVE_TARGET],
            "vocab_modes": ["basic"],
            "augmentation_configs": [AUG_OFF],
            "skip_combinations": set(),
            "max_runs": None,
        }

    if name == "focused_mnist_models":
        return {
            "description": "Focused MNIST grid: all models, native 28x28, no augmentation.",
            "run_modes": ["baseline"],
            "datasets": ["mnist"],
            "models": [
                "logistic_regression",
                "mlp",
                "random_forest",
                "extra_trees",
                "svm",
            ],
            "target_strategies": [NATIVE_TARGET],
            "vocab_modes": ["basic"],
            "augmentation_configs": [AUG_OFF],
            "skip_combinations": set(),
            "max_runs": None,
        }

    if name == "mnist_light_aug":
        return {
            "description": "MNIST grid: all models, aug_off + light random aug.",
            "run_modes": ["baseline"],
            "datasets": ["mnist"],
            "models": [
                "logistic_regression",
                "mlp",
                "random_forest",
                "extra_trees",
                "svm",
            ],
            "target_strategies": [NATIVE_TARGET],
            "vocab_modes": ["basic"],
            "augmentation_configs": [AUG_OFF, RANDOM_LIGHT],
            "skip_combinations": {
                ("baseline", "mnist", "svm", "*", "*", "random_light"),
            },
            "max_runs": None,
        }

    if name == "dataset_no_aug":
        return {
            "description": "Dataset/model comparison without augmentation.",
            "run_modes": ["baseline"],
            "datasets": ["sklearn_digits", "usps", "mnist"],
            "models": [
                "logistic_regression",
                "mlp",
                "random_forest",
                "extra_trees",
                "svm",
            ],
            "target_strategies": [NATIVE_TARGET, FORCED_28],
            "vocab_modes": ["basic"],
            "augmentation_configs": [AUG_OFF],
            "skip_combinations": {
                ("baseline", "sklearn_digits", "*", "forced_28", "*", "*"),
            },
            "max_runs": None,
        }

    if name == "sane_big_permutation":
        return {
            "description": "Big overnight grid with dangerous combos skipped.",
            "run_modes": ["baseline"],
            "datasets": ["sklearn_digits", "usps", "mnist"],
            "models": [
                "logistic_regression",
                "mlp",
                "random_forest",
                "extra_trees",
                "svm",
            ],
            "target_strategies": [NATIVE_TARGET, FORCED_28],
            "vocab_modes": ["basic"],
            "augmentation_configs": [AUG_OFF, RANDOM_LIGHT, FULL_PERMUTATION],
            "skip_combinations": {
                ("baseline", "sklearn_digits", "*", "forced_28", "*", "*"),
                ("baseline", "mnist", "*", "*", "*", "full_permutation"),
                ("baseline", "usps", "svm", "*", "*", "full_permutation"),
                ("baseline", "mnist", "svm", "*", "*", "random_light"),
            },
            "max_runs": None,
        }

    if name == "danger_full_permutation":
        return {
            "description": "Danger mode: broad grid with full permutation included.",
            "run_modes": ["baseline"],
            "datasets": ["sklearn_digits", "usps", "mnist"],
            "models": [
                "logistic_regression",
                "mlp",
                "random_forest",
                "extra_trees",
                "svm",
            ],
            "target_strategies": [NATIVE_TARGET, FORCED_28],
            "vocab_modes": ["basic"],
            "augmentation_configs": [AUG_OFF, FULL_PERMUTATION],
            "skip_combinations": {
                ("baseline", "sklearn_digits", "*", "forced_28", "*", "*"),
            },
            "max_runs": None,
        }

    raise ValueError(f"Unknown ACTIVE_PRESET: {name}")


def apply_preset_to_grid(preset_name: str) -> None:
    preset = get_preset(preset_name)

    grid.RUN_MODES_TO_TEST = preset["run_modes"]
    grid.DATASETS_TO_TEST = preset["datasets"]
    grid.MODEL_TYPES = preset["models"]
    grid.TARGET_SIZE_STRATEGIES = preset["target_strategies"]
    grid.VOCAB_MODES = preset["vocab_modes"]
    grid.AUGMENTATION_CONFIGS = preset["augmentation_configs"]
    grid.SKIP_COMBINATIONS = preset["skip_combinations"]
    grid.MAX_RUNS = preset["max_runs"]

    grid.COMPARISON_NAME = f"compare_full_grid_{preset_name}"

    grid.RUN_NOTES = [
        "Preset launcher used: training.compare_full_grid_presets.py",
        f"Active preset: {preset_name}",
        f"Preset description: {preset['description']}",
        "Each candidate saves to temp first.",
        "Only best successful candidate is promoted to current.",
    ]

    print("=" * 100)
    print("APPLIED GRID PRESET")
    print("=" * 100)
    print("Preset:", preset_name)
    print("Description:", preset["description"])
    print("Datasets:", grid.DATASETS_TO_TEST)
    print("Models:", grid.MODEL_TYPES)
    print("Targets:", [x["name"] for x in grid.TARGET_SIZE_STRATEGIES])
    print("Augmentations:", [x["name"] for x in grid.AUGMENTATION_CONFIGS])
    print("Skips:", grid.SKIP_COMBINATIONS)
    print("=" * 100)


def main() -> None:
    apply_preset_to_grid(ACTIVE_PRESET)
    grid.main()


if __name__ == "__main__":
    main()
