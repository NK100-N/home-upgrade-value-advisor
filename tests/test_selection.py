"""Selection-rule, sealed-final-test, and CLI tests on the constructed fixture."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.cli import run_final_test, run_selection
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments.selection import (
    apply_selection_rule,
    bootstrap_interval,
    expand_candidates,
)

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "configs" / "ames_fixture.toml"


def _table(rows):
    return pd.DataFrame(
        rows, columns=["candidate", "complexity", "rmse_mean", "rmse_std"]
    )


def test_simpler_candidate_within_one_sd_is_preferred() -> None:
    table = _table(
        [("mlp", 5, 100.0, 10.0), ("ridge", 1, 108.0, 9.0), ("tree", 3, 120.0, 5.0)]
    )
    assert apply_selection_rule(table, "regression")["candidate"] == "ridge"


def test_best_candidate_wins_when_others_are_outside_one_sd() -> None:
    table = _table([("mlp", 5, 100.0, 5.0), ("ridge", 1, 108.0, 9.0)])
    assert apply_selection_rule(table, "regression")["candidate"] == "mlp"


def test_classification_rule_maximizes_balanced_accuracy() -> None:
    table = pd.DataFrame(
        [("svm", 3, 0.86, 0.01), ("logistic", 1, 0.855, 0.02), ("knn", 2, 0.80, 0.01)],
        columns=[
            "candidate",
            "complexity",
            "balanced_accuracy_mean",
            "balanced_accuracy_std",
        ],
    )
    assert apply_selection_rule(table, "classification")["candidate"] == "logistic"


def test_grids_expand_to_labelled_candidates() -> None:
    labels = [c.label for c in expand_candidates(load_config(FIXTURE), "regression")]
    assert labels == [
        "ridge(alpha=1.0)",
        "ridge(alpha=10.0)",
        "decision_tree(max_depth=3)",
    ]


def test_missing_candidates_are_rejected() -> None:
    config = load_config(ROOT / "configs" / "example.toml")
    with pytest.raises(ValueError, match="No candidates"):
        expand_candidates(config, "regression")


def test_bootstrap_interval_brackets_the_point_estimate() -> None:
    rng = np.random.default_rng(0)
    observed = rng.normal(200_000, 50_000, size=300)
    predicted = observed + rng.normal(0, 20_000, size=300)
    interval = bootstrap_interval(observed, predicted, "regression", resamples=300)
    rmse = float(np.sqrt(np.mean((observed - predicted) ** 2)))
    low, high = interval["rmse"]
    assert low < rmse < high


def test_selection_then_final_test_opens_exactly_once(tmp_path) -> None:
    summary = run_selection(str(FIXTURE), tmp_path)
    assert set(summary) == {"regression", "classification"}
    table = pd.read_csv(tmp_path / "candidates_classification.csv")
    assert {"balanced_accuracy_mean", "brier_mean", "roc_auc_mean"} <= set(
        table.columns
    )

    predictions = tmp_path / "predictions.csv"
    report = run_final_test(str(FIXTURE), tmp_path, predictions)
    assert len(pd.read_csv(predictions)) == report["final_test_rows"]
    dataset = load_project_dataset(load_config(FIXTURE))
    final_rows = int(dataset.observations["yr_sold"].isin([2010]).sum())
    assert report["final_test_rows"] == final_rows
    regression = report["tasks"]["regression"]
    assert regression["selected"] == summary["regression"]["selected"]
    assert {"rmse", "mae"} <= set(regression["metrics"])
    assert {row["slice"] for row in regression["slices"]} >= {"price_tier"}
    coverage = regression["price_interval"]
    assert coverage["nominal_level"] == 0.9
    assert 0.0 <= coverage["final_test_coverage"] <= 1.0
    assert coverage["development_coverage"] == pytest.approx(0.9, abs=0.05)
    assert json.loads((tmp_path / "final_test.json").read_text())["tasks"]

    with pytest.raises(FileExistsError, match="already opened"):
        run_final_test(str(FIXTURE), tmp_path, predictions)
