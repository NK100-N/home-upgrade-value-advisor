"""Hand-computed, differential, and boundary tests for student kNN."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier as ReferenceClassifier
from sklearn.neighbors import KNeighborsRegressor as ReferenceRegressor
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor,
)
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.evaluation import cross_validate, model_fit_predict, summarize

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 3)) * [1.0, 50.0, 0.1]
    y = x @ [1.0, 0.02, 5.0] + rng.normal(scale=0.1, size=120)
    queries = rng.normal(size=(30, 3)) * [1.0, 50.0, 0.1]
    return x, y, queries


def test_hand_computed_one_dimensional_neighbors() -> None:
    x = np.array([[0.0], [1.0], [3.0], [6.0]])
    y = np.array([10.0, 20.0, 30.0, 40.0])
    model = KNeighborsRegressor(n_neighbors=2, standardize=False).fit(x, y)
    distances, indices = model.kneighbors([[2.6]])
    np.testing.assert_array_equal(indices, [[2, 1]])
    np.testing.assert_allclose(distances, [[0.4, 1.6]])
    assert model.predict([[2.6]])[0] == pytest.approx(25.0)
    weighted = KNeighborsRegressor(n_neighbors=2, weights="distance", standardize=False)
    # Weights 1/0.4 and 1/1.6, i.e. 4:1 in favor of 30.
    assert weighted.fit(x, y).predict([[2.6]])[0] == pytest.approx(28.0)


def test_exact_match_takes_all_weight_under_distance_weighting() -> None:
    x = np.array([[0.0], [1.0], [2.0]])
    model = KNeighborsRegressor(n_neighbors=3, weights="distance", standardize=False)
    assert model.fit(x, [5.0, 7.0, 9.0]).predict([[1.0]])[0] == 7.0


def test_ties_are_broken_by_training_order() -> None:
    x = np.array([[1.0], [-1.0], [1.0]])
    model = KNeighborsRegressor(n_neighbors=2, standardize=False).fit(
        x, [0.0, 1.0, 2.0]
    )
    np.testing.assert_array_equal(model.kneighbors([[0.0]])[1], [[0, 1]])


def test_k_equal_to_n_predicts_the_training_mean(data) -> None:
    x, y, queries = data
    model = KNeighborsRegressor(n_neighbors=len(y)).fit(x, y)
    np.testing.assert_allclose(model.predict(queries), y.mean())


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("k", [1, 5, 15])
def test_regressor_agrees_with_trusted_reference(data, weights: str, k: int) -> None:
    x, y, queries = data
    scaler = StandardScaler().fit(x)
    reference = ReferenceRegressor(n_neighbors=k, weights=weights, algorithm="brute")
    reference.fit(scaler.transform(x), y)
    ours = KNeighborsRegressor(n_neighbors=k, weights=weights).fit(x, y)
    np.testing.assert_allclose(
        ours.predict(queries), reference.predict(scaler.transform(queries)), rtol=1e-10
    )


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_classifier_probabilities_agree_with_trusted_reference(data, weights) -> None:
    x, y, queries = data
    labels = (y > np.median(y)).astype(int)
    scaler = StandardScaler().fit(x)
    reference = ReferenceClassifier(n_neighbors=7, weights=weights, algorithm="brute")
    reference.fit(scaler.transform(x), labels)
    ours = KNeighborsClassifier(n_neighbors=7, weights=weights).fit(x, labels)
    np.testing.assert_allclose(
        ours.predict_proba(queries),
        reference.predict_proba(scaler.transform(queries)),
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        ours.predict(queries), reference.predict(scaler.transform(queries))
    )


def test_standardization_removes_unit_dependence() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(50, 2))
    y = rng.normal(size=50)
    rescaled = x * [1000.0, 1.0]
    first = KNeighborsRegressor(n_neighbors=4).fit(x, y).predict(x[:5])
    second = KNeighborsRegressor(n_neighbors=4).fit(rescaled, y).predict(rescaled[:5])
    np.testing.assert_allclose(first, second)


def test_training_row_is_its_own_nearest_neighbor(data) -> None:
    x, y, _ = data
    model = KNeighborsRegressor(n_neighbors=1).fit(x, y)
    np.testing.assert_allclose(model.predict(x), y)


@pytest.mark.parametrize(
    "parameters", [{"n_neighbors": 0}, {"n_neighbors": 2.5}, {"weights": "gaussian"}]
)
def test_rejects_invalid_parameters(parameters) -> None:
    with pytest.raises(ValueError):
        KNeighborsRegressor(**parameters)


def test_rejects_bad_inputs_and_use_before_fit(data) -> None:
    x, y, _ = data
    with pytest.raises(RuntimeError, match="fit must be called"):
        KNeighborsRegressor().predict(x)
    with pytest.raises(ValueError, match="cannot exceed"):
        KNeighborsRegressor(n_neighbors=5).fit(x[:3], y[:3])
    with pytest.raises(ValueError, match="binary"):
        KNeighborsClassifier().fit(x, y)
    model = KNeighborsRegressor().fit(x, y)
    with pytest.raises(ValueError, match="expected 3 features"):
        model.predict(x[:, :2])


def test_registry_and_cross_validated_tasks() -> None:
    assert isinstance(create_student_algorithm("knn_regressor"), KNeighborsRegressor)
    config = load_config(ROOT / "configs" / "ames_fixture.toml")
    dataset = load_project_dataset(config)
    for task_name, factory, probability in (
        ("regression", KNeighborsRegressor, False),
        ("classification", KNeighborsClassifier, True),
    ):
        task = dataset.tasks[task_name]
        folds = cross_validate(
            dataset,
            config,
            task_name=task_name,
            fit_predict=model_fit_predict(
                lambda factory=factory: factory(n_neighbors=5),
                task.feature_columns,
                task.target_column,
                probability=probability,
            ),
        )
        assert all(np.isfinite(value) for value in summarize(folds).values())
