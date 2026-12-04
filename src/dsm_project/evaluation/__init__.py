"""Evaluation helpers that preserve task-specific meaning."""

from dsm_project.evaluation.comparison import comparison_table
from dsm_project.evaluation.cross_validation import (
    baseline_report,
    classification_scores,
    cross_validate,
    cross_validate_with_predictions,
    model_fit_predict,
    regression_scores,
    summarize,
    task_scores,
)

__all__ = [
    "baseline_report",
    "classification_scores",
    "comparison_table",
    "cross_validate",
    "cross_validate_with_predictions",
    "model_fit_predict",
    "regression_scores",
    "summarize",
    "task_scores",
]
