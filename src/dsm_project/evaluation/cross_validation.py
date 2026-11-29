"""Development-only cross-validation and the baselines every model must beat.

Nothing in this module reads the sealed final-test partition.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)

from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset
from dsm_project.data.splits import kfold_indices, time_partition

FoldPredictor = Callable[
    [pd.DataFrame, pd.DataFrame], NDArray[np.float64] | NDArray[np.int64]
]


def _folds(config: ProjectConfig, rows: int) -> list[tuple[Any, Any]]:
    folds = int(config.split.get("cv_folds", 5))
    seed = int(config.split.get("random_state", 438))
    return kfold_indices(rows, folds, seed)


def regression_scores(observed: Any, predicted: Any) -> dict[str, float]:
    """Return dollar-scale and log-scale regression errors."""

    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    scores = {
        "rmse": float(root_mean_squared_error(observed, predicted)),
        "mae": float(mean_absolute_error(observed, predicted)),
    }
    if (predicted > 0).all():
        scores["rmse_log"] = float(
            root_mean_squared_error(np.log(observed), np.log(predicted))
        )
    return scores


def cross_validate(
    dataset: ProjectDataset,
    config: ProjectConfig,
    *,
    task_name: str,
    fit_predict: FoldPredictor,
) -> pd.DataFrame:
    """Score ``fit_predict(train_rows, validation_rows)`` on development folds.

    ``fit_predict`` receives full observation frames so that baselines may use
    columns, such as the neighborhood group, that are not model features. It
    returns predictions (regression) or positive-class probabilities
    (classification) for the validation rows.
    """

    folds, _ = cross_validate_with_predictions(
        dataset, config, task_name=task_name, fit_predict=fit_predict
    )
    return folds


def classification_scores(observed: Any, probability: Any) -> dict[str, float]:
    """Return threshold, ranking, and calibration scores for P(y = 1)."""

    observed = np.asarray(observed)
    probability = np.asarray(probability, dtype=float)
    scores = {
        "balanced_accuracy": float(
            balanced_accuracy_score(observed, probability >= 0.5)
        ),
        "brier": float(brier_score_loss(observed, probability)),
    }
    if np.unique(observed).size == 2:
        scores["roc_auc"] = float(roc_auc_score(observed, probability))
    return scores


def task_scores(task_name: str, observed: Any, output: Any) -> dict[str, float]:
    """Dispatch to the regression or classification scores."""

    if task_name == "regression":
        return regression_scores(observed, output)
    return classification_scores(observed, output)


def cross_validate_with_predictions(
    dataset: ProjectDataset,
    config: ProjectConfig,
    *,
    task_name: str,
    fit_predict: FoldPredictor,
) -> tuple[pd.DataFrame, NDArray[np.float64]]:
    """Return fold scores and out-of-fold predictions for development rows.

    Prediction ``i`` comes from the model that did not see development row
    ``i`` (rows in their development order). These held-out predictions are
    what prediction intervals are calibrated on.
    """

    task = dataset.tasks[task_name]
    if task.target_column is None:
        raise ValueError("cross_validate requires a supervised task")
    development = time_partition(dataset.observations, config).development
    development = development.reset_index(drop=True)
    held_out = np.full(len(development), np.nan)
    rows = []
    for fold, (train_index, valid_index) in enumerate(_folds(config, len(development))):
        train = development.iloc[train_index]
        valid = development.iloc[valid_index]
        output = np.asarray(fit_predict(train, valid), dtype=float)
        held_out[valid_index] = output
        observed = valid[task.target_column].to_numpy()
        rows.append({"fold": fold, **task_scores(task_name, observed, output)})
    return pd.DataFrame(rows), held_out


def summarize(folds: pd.DataFrame) -> dict[str, float]:
    """Return mean and standard deviation for each fold metric."""

    summary: dict[str, float] = {}
    for column in folds.columns.drop("fold"):
        summary[f"{column}_mean"] = float(folds[column].mean())
        summary[f"{column}_std"] = float(folds[column].std(ddof=1))
    return summary


def model_fit_predict(
    make_estimator: Callable[[], Any],
    feature_columns: tuple[str, ...],
    target_column: str,
    *,
    log_target: bool = False,
    probability: bool = False,
) -> FoldPredictor:
    """Adapt any ``fit``/``predict`` estimator to :func:`cross_validate`.

    A fresh estimator is built for every fold, so no fitted state crosses
    folds. With ``log_target`` the model fits log(y) and predictions are
    returned in dollars as exp(prediction). With ``probability`` the
    estimator's ``predict_proba`` positive-class column is returned.
    """

    columns = list(feature_columns)

    def fit_predict(train: pd.DataFrame, valid: pd.DataFrame) -> NDArray[Any]:
        target = train[target_column].to_numpy(dtype=float)
        estimator = make_estimator().fit(
            train[columns].to_numpy(), np.log(target) if log_target else target
        )
        rows = valid[columns].to_numpy()
        if probability:
            output = np.asarray(estimator.predict_proba(rows))
            return output[:, 1] if output.ndim == 2 else output
        predicted = np.asarray(estimator.predict(rows), dtype=float)
        return np.exp(predicted) if log_target else predicted

    return fit_predict


def _overall_median(train: pd.DataFrame, valid: pd.DataFrame) -> NDArray[np.float64]:
    return np.full(len(valid), float(train["sale_price"].median()))


def _neighborhood_median(
    train: pd.DataFrame, valid: pd.DataFrame
) -> NDArray[np.float64]:
    medians = train.groupby("neighborhood_group")["sale_price"].median()
    fallback = float(train["sale_price"].median())
    return valid["neighborhood_group"].map(medians).fillna(fallback).to_numpy(float)


def _majority_probability(
    train: pd.DataFrame, valid: pd.DataFrame
) -> NDArray[np.float64]:
    # A constant predictor: majority label for accuracy, base rate for Brier.
    rate = float(train["neighborhood_premium"].mean())
    return np.full(len(valid), rate)


def baseline_report(dataset: ProjectDataset, config: ProjectConfig) -> pd.DataFrame:
    """Cross-validate the documented baselines on development rows only."""

    baselines = (
        ("regression", "overall_median", _overall_median),
        ("regression", "neighborhood_median", _neighborhood_median),
        ("classification", "base_rate", _majority_probability),
    )
    rows = []
    for task_name, name, predictor in baselines:
        folds = cross_validate(
            dataset, config, task_name=task_name, fit_predict=predictor
        )
        rows.append({"task": task_name, "baseline": name, **summarize(folds)})
    return pd.DataFrame(rows)
