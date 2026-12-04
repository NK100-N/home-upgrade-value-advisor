"""Analytic, differential, and boundary tests for DBSCAN and linear regression."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.cluster import DBSCAN as ReferenceDBSCAN
from sklearn.linear_model import LinearRegression as ReferenceLinear

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.density import DBSCAN, k_distance
from dsm_project.algorithms.student.linear import LinearRegression
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.evaluation import cross_validate, model_fit_predict, summarize
from dsm_project.evaluation.unsupervised import development_features

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def moons() -> np.ndarray:
    rng = np.random.default_rng(0)
    angle = rng.uniform(0, np.pi, size=150)
    upper = np.column_stack([np.cos(angle), np.sin(angle)])
    lower = np.column_stack([1 - np.cos(angle), 0.5 - np.sin(angle)])
    points = np.vstack([upper, lower]) + rng.normal(scale=0.05, size=(300, 2))
    outliers = np.array([[3.0, 3.0], [-2.0, -2.0], [3.0, -2.0]])
    return np.vstack([points, outliers])


# DBSCAN -----------------------------------------------------------------


def test_hand_computed_core_border_and_noise() -> None:
    # Points 0-3 are each within 1 of three or more points; 4 is within 1 of
    # point 3 only (a border point); 5 is isolated (noise).
    x = np.array([[0.0], [0.5], [1.0], [1.5], [2.4], [9.0]])
    model = DBSCAN(eps=1.0, min_samples=3, standardize=False).fit(x)
    np.testing.assert_array_equal(model.core_sample_indices_, [0, 1, 2, 3])
    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 0, 0, -1])
    assert model.n_clusters_ == 1


def test_two_dense_groups_and_noise() -> None:
    x = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2], [20.0]])
    labels = DBSCAN(eps=0.15, min_samples=2, standardize=False).fit_predict(x)
    np.testing.assert_array_equal(labels, [0, 0, 0, 1, 1, 1, -1])


def test_finds_non_convex_clusters_and_outliers(moons) -> None:
    model = DBSCAN(eps=0.2, min_samples=5, standardize=False).fit(moons)
    assert model.n_clusters_ == 2
    np.testing.assert_array_equal(model.labels_[-3:], [-1, -1, -1])
    assert len(set(model.labels_[:150])) == 1 and len(set(model.labels_[150:300])) == 1


@pytest.mark.parametrize(("eps", "min_samples"), [(0.1, 3), (0.2, 5), (0.3, 10)])
def test_agrees_exactly_with_trusted_dbscan(moons, eps, min_samples) -> None:
    ours = DBSCAN(eps=eps, min_samples=min_samples, standardize=False).fit(moons)
    reference = ReferenceDBSCAN(eps=eps, min_samples=min_samples).fit(moons)
    np.testing.assert_array_equal(ours.labels_, reference.labels_)
    np.testing.assert_array_equal(
        ours.core_sample_indices_, reference.core_sample_indices_
    )


def test_block_size_does_not_change_the_result(moons) -> None:
    small = DBSCAN(eps=0.2, min_samples=5, block_size=7).fit(moons)
    large = DBSCAN(eps=0.2, min_samples=5, block_size=10_000).fit(moons)
    np.testing.assert_array_equal(small.labels_, large.labels_)


def test_predict_uses_nearest_core_point_within_eps(moons) -> None:
    model = DBSCAN(eps=0.2, min_samples=5, standardize=False).fit(moons)
    core = moons[model.core_sample_indices_]
    np.testing.assert_array_equal(
        model.predict(core), model.labels_[model.core_sample_indices_]
    )
    np.testing.assert_array_equal(model.predict([[10.0, 10.0]]), [-1])


def test_min_samples_one_makes_every_point_core() -> None:
    x = np.array([[0.0], [5.0], [10.0]])
    model = DBSCAN(eps=1.0, min_samples=1, standardize=False).fit(x)
    np.testing.assert_array_equal(model.labels_, [0, 1, 2])


def test_k_distance_is_sorted_and_matches_hand_values() -> None:
    x = np.array([[0.0], [1.0], [3.0]])
    np.testing.assert_allclose(k_distance(x, 1, standardize=False), [1.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        k_distance(x, 3)


@pytest.mark.parametrize(
    "parameters",
    [{"eps": 0.0}, {"eps": float("inf")}, {"min_samples": 0}, {"block_size": 0}],
)
def test_dbscan_rejects_invalid_parameters(parameters) -> None:
    with pytest.raises(ValueError):
        DBSCAN(**parameters)


def test_dbscan_rejects_bad_inputs_and_use_before_fit(moons) -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        DBSCAN().predict(moons)
    with pytest.raises(ValueError, match="finite"):
        DBSCAN().fit(np.array([[0.0], [np.nan]]))
    model = DBSCAN().fit(moons)
    with pytest.raises(ValueError, match="expected 2 features"):
        model.predict(np.ones((2, 3)))


def test_dbscan_on_development_features() -> None:
    config = load_config(ROOT / "configs" / "ames_fixture.toml")
    x = development_features(load_project_dataset(config), config)
    model = create_student_algorithm("dbscan", eps=3.0, min_samples=5).fit(x)
    assert model.labels_.shape == (x.shape[0],)
    assert model.labels_.min() >= -1


# Linear regression --------------------------------------------------------


@pytest.fixture
def linear_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(80, 3)) * [1.0, 20.0, 0.5]
    y = x @ [3.0, -0.2, 8.0] + 4.0 + rng.normal(scale=0.5, size=80)
    return x, y


@pytest.mark.parametrize("solver", ["exact", "gradient_descent"])
def test_recovers_an_exact_affine_rule(solver: str) -> None:
    x = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 3.0], [3.0, 1.0]])
    y = 2.0 + x @ [1.5, -0.5]
    model = LinearRegression(solver=solver, tol=1e-12).fit(x, y)
    np.testing.assert_allclose(model.coef_, [1.5, -0.5], atol=1e-8)
    assert model.intercept_ == pytest.approx(2.0, abs=1e-8)


@pytest.mark.parametrize("solver", ["exact", "gradient_descent"])
def test_agrees_with_trusted_least_squares(linear_data, solver: str) -> None:
    x, y = linear_data
    ours = LinearRegression(solver=solver, tol=1e-10).fit(x, y)
    reference = ReferenceLinear().fit(x, y)
    np.testing.assert_allclose(ours.coef_, reference.coef_, rtol=1e-6)
    assert ours.intercept_ == pytest.approx(reference.intercept_, rel=1e-6)


def test_gradient_descent_loss_decreases_and_converges(linear_data) -> None:
    x, y = linear_data
    model = LinearRegression(solver="gradient_descent").fit(x, y)
    assert model.converged_
    assert np.all(np.diff(model.loss_curve_) <= 1e-12)


def test_residuals_are_orthogonal_to_the_features(linear_data) -> None:
    x, y = linear_data
    model = LinearRegression().fit(x, y)
    residual = y - model.predict(x)
    np.testing.assert_allclose(x.T @ residual, 0.0, atol=1e-8)
    assert residual.sum() == pytest.approx(0.0, abs=1e-8)


def test_too_large_a_step_diverges_with_a_clear_error(linear_data) -> None:
    x, y = linear_data
    with pytest.raises(FloatingPointError, match="learning_rate"):
        LinearRegression(solver="gradient_descent", learning_rate=50.0).fit(x, y)


@pytest.mark.parametrize(
    "parameters",
    [{"solver": "qr"}, {"learning_rate": 0.0}, {"max_iter": 0}, {"tol": -1.0}],
)
def test_linear_rejects_invalid_parameters(parameters) -> None:
    with pytest.raises(ValueError):
        LinearRegression(**parameters)


def test_linear_rejects_bad_inputs_and_use_before_fit(linear_data) -> None:
    x, y = linear_data
    with pytest.raises(RuntimeError, match="fit must be called"):
        LinearRegression().predict(x)
    with pytest.raises(ValueError, match="one value per observation"):
        LinearRegression().fit(x, y[:-1])
    with pytest.raises(ValueError, match="expected 3 features"):
        LinearRegression().fit(x, y).predict(x[:, :2])


def test_linear_regression_on_the_price_task() -> None:
    config = load_config(ROOT / "configs" / "ames_fixture.toml")
    dataset = load_project_dataset(config)
    task = dataset.tasks["regression"]
    folds = cross_validate(
        dataset,
        config,
        task_name="regression",
        fit_predict=model_fit_predict(
            lambda: create_student_algorithm("linear_regression"),
            task.feature_columns,
            task.target_column,
            log_target=True,
        ),
    )
    assert np.isfinite(summarize(folds)["rmse_mean"])
