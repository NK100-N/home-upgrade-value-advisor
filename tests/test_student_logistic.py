"""Mathematical, differential, and boundary tests for student logistic regression."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression as ReferenceLogistic

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.logistic import (
    LogisticRegression,
    logistic_gradient,
    logistic_objective,
    sigmoid,
)
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.evaluation import cross_validate, model_fit_predict, summarize

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3)) * [1.0, 5.0, 0.2]
    logits = x @ [1.5, -0.3, 4.0] - 0.5
    y = (rng.uniform(size=200) < sigmoid(logits)).astype(int)
    return x, y


def test_sigmoid_is_stable_and_symmetric() -> None:
    t = np.array([-1000.0, -5.0, 0.0, 5.0, 1000.0])
    p = sigmoid(t)
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p + sigmoid(-t), 1.0)
    assert p[2] == 0.5 and p[0] == 0.0 and p[-1] == 1.0


def test_objective_is_finite_for_extreme_margins() -> None:
    x = np.array([[1000.0], [-1000.0]])
    value = logistic_objective(x, np.array([0.0, 1.0]), np.array([1.0]), 0.0, 0.0)
    assert value == pytest.approx(2000.0)


def test_gradient_matches_finite_differences(data) -> None:
    x, y = data
    rng = np.random.default_rng(1)
    w, b, alpha, step = rng.normal(size=3) * 0.3, 0.2, 0.7, 1e-6
    grad_w, grad_b = logistic_gradient(x, y, w, b, alpha)
    for j in range(3):
        e = np.zeros(3)
        e[j] = step
        numeric = (
            logistic_objective(x, y, w + e, b, alpha)
            - logistic_objective(x, y, w - e, b, alpha)
        ) / (2 * step)
        assert grad_w[j] == pytest.approx(numeric, rel=1e-5)
    numeric_b = (
        logistic_objective(x, y, w, b + step, alpha)
        - logistic_objective(x, y, w, b - step, alpha)
    ) / (2 * step)
    assert grad_b == pytest.approx(numeric_b, rel=1e-5)


def test_gradient_vanishes_at_the_solution(data) -> None:
    x, y = data
    model = LogisticRegression(alpha=1.0, standardize=False).fit(x, y)
    assert model.converged_
    grad_w, grad_b = logistic_gradient(x, y, model.coef_, model.intercept_, 1.0)
    np.testing.assert_allclose(grad_w, 0.0, atol=1e-5)
    assert grad_b == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("alpha", [0.1, 1.0, 10.0])
def test_agrees_with_trusted_logistic_regression(data, alpha: float) -> None:
    # Reference objective: 0.5||w||^2 + C * sum(log-loss), so C = 1 / alpha.
    x, y = data
    ours = LogisticRegression(alpha=alpha, standardize=False).fit(x, y)
    reference = ReferenceLogistic(C=1.0 / alpha, tol=1e-12, max_iter=10_000).fit(x, y)
    np.testing.assert_allclose(ours.coef_, reference.coef_[0], rtol=1e-5, atol=1e-6)
    assert ours.intercept_ == pytest.approx(reference.intercept_[0], rel=1e-5)
    np.testing.assert_allclose(
        ours.predict_proba(x), reference.predict_proba(x), atol=1e-6
    )


def test_intercept_only_solution_is_the_log_odds_of_the_base_rate() -> None:
    x = np.zeros((10, 1))
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    model = LogisticRegression(alpha=1.0, standardize=False).fit(x, y)
    assert model.predict_proba(x)[0, 1] == pytest.approx(0.3)


def test_separable_data_stay_finite_with_a_penalty() -> None:
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    model = LogisticRegression(alpha=0.01).fit(x, y)
    assert np.isfinite(model.coef_).all()
    np.testing.assert_array_equal(model.predict(x), y)


def test_penalty_shrinks_weights(data) -> None:
    x, y = data
    norms = [
        np.linalg.norm(LogisticRegression(alpha=a).fit(x, y).coef_ * x.std(axis=0))
        for a in (0.01, 1.0, 10.0, 100.0)
    ]
    assert all(
        later < earlier for earlier, later in zip(norms, norms[1:], strict=False)
    )


def test_probabilities_are_valid_and_predict_uses_threshold(data) -> None:
    x, y = data
    model = LogisticRegression().fit(x, y)
    proba = model.predict_proba(x)
    assert proba.shape == (200, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert ((proba >= 0) & (proba <= 1)).all()
    np.testing.assert_array_equal(model.predict(x), proba[:, 1] >= 0.5)
    assert model.predict(x, threshold=0.0).all()


@pytest.mark.parametrize(
    "parameters",
    [{"alpha": -1.0}, {"alpha": float("nan")}, {"max_iter": 0}, {"tol": 0.0}],
)
def test_rejects_invalid_parameters(parameters) -> None:
    with pytest.raises(ValueError):
        LogisticRegression(**parameters)


def test_rejects_bad_inputs_and_use_before_fit(data) -> None:
    x, y = data
    with pytest.raises(RuntimeError, match="fit must be called"):
        LogisticRegression().predict_proba(x)
    with pytest.raises(ValueError, match="binary"):
        LogisticRegression().fit(x, y + 1)
    with pytest.raises(ValueError, match="both classes"):
        LogisticRegression().fit(x, np.zeros(200, dtype=int))
    with pytest.raises(ValueError, match="one value per observation"):
        LogisticRegression().fit(x, y[:-1])
    model = LogisticRegression().fit(x, y)
    with pytest.raises(ValueError, match="expected 3 features"):
        model.predict(x[:, :2])


def test_registry_and_cross_validated_premium_task() -> None:
    model = create_student_algorithm("logistic_regression", alpha=2.0)
    assert isinstance(model, LogisticRegression)

    config = load_config(ROOT / "configs" / "ames_fixture.toml")
    dataset = load_project_dataset(config)
    task = dataset.tasks["classification"]
    folds = cross_validate(
        dataset,
        config,
        task_name="classification",
        fit_predict=model_fit_predict(
            lambda: LogisticRegression(alpha=2.0),
            task.feature_columns,
            task.target_column,
            probability=True,
        ),
    )
    summary = summarize(folds)
    assert 0.0 <= summary["brier_mean"] <= 1.0
    assert 0.0 <= summary["balanced_accuracy_mean"] <= 1.0
