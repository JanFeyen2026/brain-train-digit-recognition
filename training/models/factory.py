from __future__ import annotations

from training.models.logistic_regression_model import (
    build_model as build_logistic_regression,
)
from training.models.mlp_model import build_model as build_mlp
from training.models.random_forest_model import build_model as build_random_forest
from training.models.extra_trees_model import build_model as build_extra_trees
from training.models.svm_model import build_model as build_svm


def build_model_from_config(config):
    model_type = getattr(config, "model_type", "logistic_regression")

    if model_type == "logistic_regression":
        return build_logistic_regression()

    if model_type == "mlp":
        return build_mlp()

    if model_type == "random_forest":
        return build_random_forest()

    if model_type == "extra_trees":
        return build_extra_trees()

    if model_type == "svm":
        return build_svm()

    raise ValueError(
        f"Unsupported model_type='{model_type}'. "
        "Supported values: logistic_regression, mlp, random_forest, extra_trees, svm"
    )