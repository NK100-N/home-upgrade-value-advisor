"""Hand-computed, differential, and boundary tests for student CART trees."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier as ReferenceClassifier
from sklearn.tree import DecisionTreeRegressor as ReferenceRegressor

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    best_split,
)
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.evaluation import cross_validate, model_fit_predict, summarize

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(150, 4))
    y = np.where(x[:, 0] > 0, 3.0, -1.0) + x[:, 1] ** 2 + rng.normal(size=150) * 0.2
    queries = rng.normal(size=(40, 4))
    return x, y, queries


def test_hand_computed_best_split() -> None:
    # Splitting between 2 and 10 leaves two constant groups: zero error.
    x = np.array([[1.0], [2.0], [10.0], [11.0]])
    y = np.array([0.0, 0.0, 5.0, 5.0])
    feature, threshold, cost = best_split(x, y, np.array([0]), 1)
    assert (feature, threshold, cost) == (0, 6.0, 0.0)


def test_split_ignores_ties_and_respects_leaf_size() -> None:
    x = np.array([[1.0], [1.0], [1.0], [2.0]])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    # Only the threshold between 1 and 2 is legal; ties may not be separated.
    assert best_split(x, y, np.array([0]), 1)[1] == 1.5
    assert best_split(x, y, np.array([0]), 2)[0] == -1


def test_squared_error_cost_equals_half_weighted_gini() -> None:
    labels = np.array([0.0, 1.0, 1.0, 0.0, 1.0])
    n, p = labels.size, labels.mean()
    squared_error = ((labels - p) ** 2).sum()
    assert squared_error == pytest.approx(0.5 * n * 2 * p * (1 - p))


def test_depth_zero_is_the_training_mean(data) -> None:
    x, y, queries = data
    model = DecisionTreeRegressor(max_depth=0).fit(x, y)
    np.testing.assert_allclose(model.predict(queries), y.mean())
    assert model.node_count == 1


def test_unrestricted_tree_interpolates_distinct_rows(data) -> None:
    x, y, _ = data
    model = DecisionTreeRegressor().fit(x, y)
    np.testing.assert_allclose(model.predict(x), y)
    reference = ReferenceRegressor(random_state=0).fit(x, y)
    assert model.node_count == reference.tree_.node_count == 2 * len(y) - 1


# Small deep nodes can have exactly tied splits on different features; the
# reference breaks them with a random feature order, this tree by lowest index.
# Exact agreement is therefore checked where ties cannot occur.
@pytest.mark.parametrize(
    ("depth", "min_leaf"), [(1, 1), (3, 1), (1, 5), (3, 5), (6, 5), (None, 5)]
)
def test_regressor_agrees_with_trusted_reference(data, depth, min_leaf) -> None:
    x, y, queries = data
    ours = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf).fit(x, y)
    reference = ReferenceRegressor(
        max_depth=depth, min_samples_leaf=min_leaf, random_state=0
    ).fit(x, y)
    np.testing.assert_allclose(ours.predict(queries), reference.predict(queries))
    assert ours.get_depth() == reference.get_depth()
    assert ours.node_count == reference.tree_.node_count
    np.testing.assert_allclose(
        ours.feature_importances_, reference.feature_importances_, atol=1e-10
    )


@pytest.mark.parametrize("depth", [2, 4, None])
def test_classifier_agrees_with_trusted_gini_tree(data, depth) -> None:
    x, y, queries = data
    labels = (y > np.median(y)).astype(int)
    ours = DecisionTreeClassifier(max_depth=depth).fit(x, labels)
    reference = ReferenceClassifier(max_depth=depth, random_state=0).fit(x, labels)
    np.testing.assert_allclose(
        ours.predict_proba(queries), reference.predict_proba(queries)
    )


def test_random_feature_subsets_are_reproducible(data) -> None:
    x, y, queries = data
    first = DecisionTreeRegressor(max_features="sqrt", random_state=7).fit(x, y)
    second = DecisionTreeRegressor(max_features="sqrt", random_state=7).fit(x, y)
    np.testing.assert_array_equal(first.predict(queries), second.predict(queries))


def test_importance_finds_the_informative_feature(data) -> None:
    x, y, _ = data
    model = DecisionTreeRegressor(max_depth=1).fit(x, y)
    assert model.feature_importances_.argmax() == 0
    assert model.feature_importances_.sum() == pytest.approx(1.0)


def test_constant_targets_give_a_single_leaf() -> None:
    x = np.arange(10.0).reshape(-1, 1)
    model = DecisionTreeRegressor().fit(x, np.full(10, 4.0))
    assert model.node_count == 1
    np.testing.assert_array_equal(model.feature_importances_, [0.0])


@pytest.mark.parametrize(
    "parameters",
    [
        {"max_depth": -1},
        {"min_samples_split": 1},
        {"min_samples_leaf": 0},
        {"max_features": "log2"},
        {"max_features": 1.5},
        {"max_features": 0},
    ],
)
def test_rejects_invalid_parameters(parameters) -> None:
    with pytest.raises(ValueError):
        DecisionTreeRegressor(**parameters)


def test_rejects_bad_inputs_and_use_before_fit(data) -> None:
    x, y, _ = data
    with pytest.raises(RuntimeError, match="fit must be called"):
        DecisionTreeRegressor().predict(x)
    with pytest.raises(ValueError, match="binary"):
        DecisionTreeClassifier().fit(x, y)
    model = DecisionTreeRegressor(max_depth=2).fit(x, y)
    with pytest.raises(ValueError, match="expected 4 features"):
        model.predict(x[:, :3])


def test_registry_and_cross_validated_tasks() -> None:
    assert isinstance(
        create_student_algorithm("decision_tree_regressor"), DecisionTreeRegressor
    )
    config = load_config(ROOT / "configs" / "ames_fixture.toml")
    dataset = load_project_dataset(config)
    for task_name, factory, probability in (
        ("regression", DecisionTreeRegressor, False),
        ("classification", DecisionTreeClassifier, True),
    ):
        task = dataset.tasks[task_name]
        folds = cross_validate(
            dataset,
            config,
            task_name=task_name,
            fit_predict=model_fit_predict(
                lambda factory=factory: factory(max_depth=3),
                task.feature_columns,
                task.target_column,
                probability=probability,
            ),
        )
        assert all(np.isfinite(value) for value in summarize(folds).values())
