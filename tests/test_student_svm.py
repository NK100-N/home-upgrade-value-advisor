"""Geometric, optimality, differential, and boundary tests for the student SVM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.svm import SVC

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.svm import (
    SupportVectorClassifier,
    kernel_matrix,
    smo_solve,
)
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.evaluation import cross_validate, model_fit_predict, summarize

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def circles() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(160, 2))
    labels = ((x**2).sum(axis=1) + rng.normal(scale=0.3, size=160) > 1.4).astype(int)
    queries = rng.normal(size=(50, 2))
    return x, labels, queries


def test_hand_computed_maximum_margin_on_two_points() -> None:
    # Points at -1 and +1: the margin boundary is x = 0 with w = 1, b = 0,
    # and both points are support vectors with alpha = 1/2.
    x = np.array([[-1.0], [1.0]])
    model = SupportVectorClassifier(c=100.0, kernel="linear", standardize=False)
    model.fit(x, [0, 1])
    np.testing.assert_allclose(
        model.decision_function([[-1.0], [0.0], [1.0]]), [-1, 0, 1]
    )
    np.testing.assert_allclose(np.abs(model.dual_coef_), [0.5, 0.5])


def test_separable_linear_margin_and_support_vectors() -> None:
    x = np.array(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [3.0, 3.0], [4.0, 3.0], [3.0, 4.0]]
    )
    labels = np.array([0, 0, 0, 1, 1, 1])
    model = SupportVectorClassifier(c=1e3, kernel="linear", standardize=False).fit(
        x, labels
    )
    margins = (2 * labels - 1) * model.decision_function(x)
    assert margins.min() == pytest.approx(1.0, abs=1e-3)
    assert set(model.support_) <= {1, 2, 3}


def test_dual_solution_satisfies_kkt_conditions(circles) -> None:
    x, labels, _ = circles
    signs = 2.0 * labels - 1.0
    gram = kernel_matrix(x, x, "rbf", 0.5)
    alpha, intercept, _, converged = smo_solve(gram, signs, 2.0, 1e-6, 100_000)
    assert converged
    assert abs(signs @ alpha) < 1e-10
    assert ((alpha >= 0) & (alpha <= 2.0)).all()
    margin = signs * (gram @ (alpha * signs) + intercept)
    free = (alpha > 1e-8) & (alpha < 2.0 - 1e-8)
    np.testing.assert_allclose(margin[free], 1.0, atol=1e-4)
    assert (margin[alpha < 1e-8] >= 1.0 - 1e-4).all()
    assert (margin[alpha > 2.0 - 1e-8] <= 1.0 + 1e-4).all()


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
@pytest.mark.parametrize("c", [0.1, 1.0, 10.0])
def test_agrees_with_trusted_svc(circles, kernel: str, c: float) -> None:
    x, labels, queries = circles
    ours = SupportVectorClassifier(c=c, kernel=kernel, standardize=False, tol=1e-6)
    ours.fit(x, labels)
    reference = SVC(C=c, kernel=kernel, gamma="scale", tol=1e-6).fit(x, labels)
    np.testing.assert_allclose(
        ours.decision_function(queries),
        reference.decision_function(queries),
        atol=1e-3,
    )
    np.testing.assert_array_equal(ours.support_, np.sort(reference.support_))


def test_rbf_learns_a_boundary_a_linear_kernel_cannot(circles) -> None:
    x, labels, _ = circles
    rbf = SupportVectorClassifier(c=1.0).fit(x, labels)
    linear = SupportVectorClassifier(c=1.0, kernel="linear").fit(x, labels)
    assert (rbf.predict(x) == labels).mean() > (
        linear.predict(x) == labels
    ).mean() + 0.2


def test_platt_probabilities_are_monotone_in_the_score(circles) -> None:
    x, labels, queries = circles
    model = SupportVectorClassifier(probability=True).fit(x, labels)
    proba = model.predict_proba(queries)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    order = np.argsort(model.decision_function(queries))
    assert np.all(np.diff(proba[order, 1]) >= -1e-12)
    assert model.platt_[0] > 0


def test_predict_proba_requires_calibration(circles) -> None:
    x, labels, _ = circles
    model = SupportVectorClassifier().fit(x, labels)
    with pytest.raises(RuntimeError, match="probability=True"):
        model.predict_proba(x)


@pytest.mark.parametrize(
    "parameters",
    [
        {"c": 0.0},
        {"kernel": "poly"},
        {"gamma": -1.0},
        {"gamma": "auto"},
        {"calibration_folds": 1},
        {"tol": 0.0},
        {"max_iter": 0},
    ],
)
def test_rejects_invalid_parameters(parameters) -> None:
    with pytest.raises(ValueError):
        SupportVectorClassifier(**parameters)


def test_rejects_bad_inputs_and_use_before_fit(circles) -> None:
    x, labels, _ = circles
    with pytest.raises(RuntimeError, match="fit must be called"):
        SupportVectorClassifier().predict(x)
    with pytest.raises(ValueError, match="both classes"):
        SupportVectorClassifier().fit(x, np.zeros(160, dtype=int))
    with pytest.raises(ValueError, match="binary"):
        SupportVectorClassifier().fit(x, labels + 2)
    model = SupportVectorClassifier().fit(x, labels)
    with pytest.raises(ValueError, match="expected 2 features"):
        model.predict(np.ones((3, 3)))


def test_registry_and_cross_validated_premium_task() -> None:
    model = create_student_algorithm("svm_classifier", c=2.0)
    assert isinstance(model, SupportVectorClassifier)
    config = load_config(ROOT / "configs" / "ames_fixture.toml")
    dataset = load_project_dataset(config)
    task = dataset.tasks["classification"]
    folds = cross_validate(
        dataset,
        config,
        task_name="classification",
        fit_predict=model_fit_predict(
            lambda: SupportVectorClassifier(probability=True),
            task.feature_columns,
            task.target_column,
            probability=True,
        ),
    )
    summary = summarize(folds)
    assert 0.0 <= summary["brier_mean"] <= 1.0
