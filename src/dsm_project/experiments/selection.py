"""Candidate comparison, the one-standard-deviation selection rule, and the
single opening of the sealed final test.

Selection uses development rows only. The rule from the product contract:

* regression: lowest mean cross-validated RMSE in dollars;
* classification: highest mean cross-validated balanced accuracy;
* in both cases, the simplest candidate (lowest declared complexity) whose
  mean is within one fold standard deviation of the best is preferred.

The final test is opened by :func:`open_final_test`, which writes its report
to a file and refuses to run again once that file exists. Nothing in model
selection reads the 2010 rows.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dsm_project.algorithms import create_student_algorithm
from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset
from dsm_project.data.splits import time_partition
from dsm_project.evaluation.cross_validation import (
    cross_validate_with_predictions,
    model_fit_predict,
    summarize,
    task_scores,
)

PRIMARY_METRIC = {
    "regression": ("rmse", False),
    "classification": ("balanced_accuracy", True),
}


@dataclass(frozen=True)
class Candidate:
    """One fully specified model: registry name, parameters, and complexity."""

    task: str
    family: str
    algorithm: str
    parameters: dict[str, Any] = field(default_factory=dict)
    complexity: int = 1
    log_target: bool = False

    @property
    def label(self) -> str:
        settings = ", ".join(f"{k}={v}" for k, v in sorted(self.parameters.items()))
        return f"{self.family}({settings})" if settings else self.family

    def build(self) -> Any:
        parameters = dict(self.parameters)
        if self.task == "classification" and self.algorithm == "svm_classifier":
            # Brier score and ROC AUC need probabilities.
            parameters.setdefault("probability", True)
        return create_student_algorithm(self.algorithm, **parameters)

    def fit_predict(self, dataset: ProjectDataset):
        task = dataset.tasks[self.task]
        return model_fit_predict(
            self.build,
            task.feature_columns,
            task.target_column,
            log_target=self.log_target,
            probability=self.task == "classification",
        )


def expand_candidates(config: ProjectConfig, task_name: str) -> list[Candidate]:
    """Expand the ``[[candidates.<task>]]`` grids of the configuration."""

    candidates = []
    for entry in config.candidates.get(task_name, []):
        grid = entry.get("grid", {})
        keys = sorted(grid)
        for values in itertools.product(*(grid[key] for key in keys)) if keys else [()]:
            parameters = dict(entry.get("parameters", {}))
            parameters.update(zip(keys, values, strict=True))
            candidates.append(
                Candidate(
                    task=task_name,
                    family=entry["family"],
                    algorithm=entry["algorithm"],
                    parameters=parameters,
                    complexity=int(entry.get("complexity", 1)),
                    log_target=bool(entry.get("log_target", False)),
                )
            )
    if not candidates:
        raise ValueError(f"No candidates are configured for task {task_name!r}")
    return candidates


def evaluate_candidates(
    dataset: ProjectDataset, config: ProjectConfig, candidates: list[Candidate]
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Cross-validate each candidate; return a summary table and OOF predictions."""

    rows, held_out = [], {}
    for candidate in candidates:
        folds, predictions = cross_validate_with_predictions(
            dataset,
            config,
            task_name=candidate.task,
            fit_predict=candidate.fit_predict(dataset),
        )
        held_out[candidate.label] = predictions
        rows.append(
            {
                "candidate": candidate.label,
                "family": candidate.family,
                "complexity": candidate.complexity,
                **summarize(folds),
            }
        )
    return pd.DataFrame(rows), held_out


def apply_selection_rule(table: pd.DataFrame, task_name: str) -> pd.Series:
    """Return the selected row under the one-standard-deviation rule."""

    metric, higher_is_better = PRIMARY_METRIC[task_name]
    mean, std = table[f"{metric}_mean"], table[f"{metric}_std"]
    best = mean.idxmax() if higher_is_better else mean.idxmin()
    if higher_is_better:
        eligible = table[mean >= mean[best] - std[best]]
        ordered = eligible.sort_values(
            ["complexity", f"{metric}_mean"], ascending=[True, False]
        )
    else:
        eligible = table[mean <= mean[best] + std[best]]
        ordered = eligible.sort_values(["complexity", f"{metric}_mean"])
    return ordered.iloc[0]


@dataclass(frozen=True)
class Selection:
    """The chosen candidate for one task and the evidence behind it."""

    task: str
    candidate: Candidate
    best_label: str
    table: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "selected": self.candidate.label,
            "best_mean": self.best_label,
            "candidate": asdict(self.candidate),
            "rule": "simplest candidate within one fold SD of the best mean",
        }


def select(
    dataset: ProjectDataset, config: ProjectConfig, task_name: str
) -> tuple[Selection, dict[str, np.ndarray]]:
    """Evaluate the configured candidates for a task and apply the rule."""

    candidates = expand_candidates(config, task_name)
    table, held_out = evaluate_candidates(dataset, config, candidates)
    metric, higher_is_better = PRIMARY_METRIC[task_name]
    means = table[f"{metric}_mean"]
    best = table.loc[means.idxmax() if higher_is_better else means.idxmin()]
    chosen = apply_selection_rule(table, task_name)
    candidate = next(c for c in candidates if c.label == chosen["candidate"])
    return Selection(task_name, candidate, str(best["candidate"]), table), held_out


def bootstrap_interval(
    observed: np.ndarray,
    output: np.ndarray,
    task_name: str,
    *,
    resamples: int = 2000,
    seed: int = 438,
    level: float = 0.95,
) -> dict[str, list[float]]:
    """Return percentile bootstrap intervals for each final-test metric."""

    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {}
    for _ in range(resamples):
        rows = rng.integers(0, observed.size, size=observed.size)
        if task_name == "classification" and np.unique(observed[rows]).size < 2:
            continue
        for name, value in task_scores(task_name, observed[rows], output[rows]).items():
            draws.setdefault(name, []).append(value)
    tail = 100 * (1 - level) / 2
    return {
        name: [float(np.percentile(v, tail)), float(np.percentile(v, 100 - tail))]
        for name, v in draws.items()
    }


def slice_report(
    frame: pd.DataFrame, observed: np.ndarray, output: np.ndarray, task_name: str
) -> list[dict[str, Any]]:
    """Return metrics by neighborhood, age band, price tier, and kitchen quality."""

    age = frame["yr_sold"] - frame["year_built"]
    slices = {
        "neighborhood": frame["neighborhood_group"],
        "age_band": pd.cut(
            age, [-1, 10, 30, 60, 200], labels=["0-10", "11-30", "31-60", "60+"]
        ),
        "price_tier": pd.qcut(frame["sale_price"], 3, labels=["low", "middle", "high"]),
        "kitchen_qual": frame["kitchen_qual"].map(
            {1: "Po", 2: "Fa", 3: "TA", 4: "Gd", 5: "Ex"}
        ),
    }
    rows = []
    for name, groups in slices.items():
        for level in pd.unique(groups.dropna()):
            mask = (groups == level).to_numpy()
            if mask.sum() < 5:
                continue
            if task_name == "classification" and np.unique(observed[mask]).size < 2:
                scores = {
                    "accuracy": float(((output[mask] >= 0.5) == observed[mask]).mean())
                }
            else:
                scores = task_scores(task_name, observed[mask], output[mask])
            rows.append(
                {"slice": name, "level": str(level), "rows": int(mask.sum()), **scores}
            )
    return rows


def open_final_test(
    dataset: ProjectDataset,
    config: ProjectConfig,
    selections: dict[str, Selection],
    report_path: str | Path,
    predictions_path: str | Path | None = None,
    *,
    interval_level: float = 0.9,
) -> dict[str, Any]:
    """Fit each selected model on all development rows and score 2010 once.

    For regression, the report also gives the final-test coverage of the
    product's price interval: development out-of-fold log-residual quantiles
    at ``interval_level``, applied to the 2010 predictions. Row-level
    predictions go to ``predictions_path``, which should be git-ignored
    because it contains sale prices from the raw data.

    Raises
    ------
    FileExistsError
        If the final-test report already exists: the test set has been opened.
    """

    path = Path(report_path)
    if path.exists():
        raise FileExistsError(
            f"The final test was already opened ({path}); it is not reopened."
        )
    partition = time_partition(dataset.observations, config)
    development, final = partition.development, partition.final_test
    report: dict[str, Any] = {
        "opened_at": datetime.now(tz=UTC).isoformat(),
        "development_rows": len(development),
        "final_test_rows": len(final),
        "final_test_years": [int(v) for v in config.split["final_test_values"]],
        "tasks": {},
    }
    rows = final[[dataset.identifier, "yr_sold", "neighborhood_group"]].copy()
    for task_name, selection in selections.items():
        task = dataset.tasks[task_name]
        fit_predict = selection.candidate.fit_predict(dataset)
        output = np.asarray(fit_predict(development, final), dtype=float)
        observed = final[task.target_column].to_numpy()
        baseline = _final_baseline(task_name, development, final)
        entry = {
            "selected": selection.candidate.label,
            "metrics": task_scores(task_name, observed, output),
            "intervals_95": bootstrap_interval(observed, output, task_name),
            "baseline": baseline,
            "baseline_metrics": task_scores(task_name, observed, baseline["output"]),
            "slices": slice_report(final, observed, output, task_name),
        }
        del baseline["output"]
        if task_name == "regression" and selection.candidate.log_target:
            entry["price_interval"] = _interval_coverage(
                dataset, config, selection.candidate, observed, output, interval_level
            )
        report["tasks"][task_name] = entry
        rows[f"{task_name}_observed"] = observed
        rows[f"{task_name}_predicted"] = output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if predictions_path is not None:
        Path(predictions_path).parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(predictions_path, index=False)
    return report


def _interval_coverage(
    dataset: ProjectDataset,
    config: ProjectConfig,
    candidate: Candidate,
    observed: np.ndarray,
    output: np.ndarray,
    level: float,
) -> dict[str, float]:
    """Calibrate on development out-of-fold residuals; measure 2010 coverage."""

    _, held_out = cross_validate_with_predictions(
        dataset,
        config,
        task_name="regression",
        fit_predict=candidate.fit_predict(dataset),
    )
    development = time_partition(dataset.observations, config).development
    residuals = np.log(development["sale_price"].to_numpy(float)) - np.log(held_out)
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(residuals, [tail, 1.0 - tail])
    inside = (observed >= output * np.exp(low)) & (observed <= output * np.exp(high))
    return {
        "nominal_level": level,
        "log_quantiles": [float(low), float(high)],
        "development_coverage": float(
            np.mean((residuals >= low) & (residuals <= high))
        ),
        "final_test_coverage": float(inside.mean()),
    }


def _final_baseline(
    task_name: str, development: pd.DataFrame, final: pd.DataFrame
) -> dict[str, Any]:
    if task_name == "regression":
        medians = development.groupby("neighborhood_group")["sale_price"].median()
        fallback = float(development["sale_price"].median())
        output = (
            final["neighborhood_group"].map(medians).fillna(fallback).to_numpy(float)
        )
        return {"name": "neighborhood_median", "output": output}
    rate = float(development["neighborhood_premium"].mean())
    return {"name": "base_rate", "output": np.full(len(final), rate)}
