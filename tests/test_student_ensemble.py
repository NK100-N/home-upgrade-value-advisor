"""Structural, differential, and boundary tests for student tree ensembles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier as ReferenceBoostClassifier
from sklearn.ensemble import GradientBoostingRegressor as ReferenceBoostRegressor

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.tree import DecisionTreeRegressor
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.evaluation import cross_validate, model_fit_predict, summarize

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 5))
    signal = np.sin(2 * x[:, 0]) + x[:, 1] * x[:, 2]
    y = signal + rng.normal(scale=0.5, size=300)
    queries = rng.normal(size=(200, 5))
    truth = np.sin(2 * queries[:, 0]) + queries[:, 1] * queries[:, 2]
    return x, y, queries, truth


def test_one_unbagged_tree_with_all_features_is_a_single_tree(data) -> None:
    x, y, queries, _ = data
    forest = RandomForestRegressor(
        n_estimators=1, bootstrap=False, max_features=None, max_depth=4
    ).fit(x, y)
    tree = DecisionTreeRegressor(max_depth=4).fit(x, y)
    np.testing.assert_allclose(forest.predict(queries), tree.predict(queries))


def test_forest_beats_a_single_deep_tree_on_held_out_rows(data) -> None:
    x, y, queries, truth = data
    tree_error = np.mean(
        (DecisionTreeRegressor().fit(x, y).predict(queries) - truth) ** 2
    )
    forest = RandomForestRegressor(n_estimators=60, random_state=0).fit(x, y)
    forest_error = np.mean((forest.predict(queries) - truth) ** 2)
    assert forest_error < 0.7 * tree_error


def test_forest_is_reproducible_and_seed_sensitive(data) -> None:
    x, y, queries, _ = data
    first = RandomForestRegressor(n_estimators=5, random_state=3).fit(x, y)
    second = RandomForestRegressor(n_estimators=5, random_state=3).fit(x, y)
    other = RandomForestRegressor(n_estimators=5, random_state=4).fit(x, y)
    np.testing.assert_array_equal(first.predict(queries), second.predict(queries))
    assert not np.array_equal(first.predict(queries), other.predict(queries))


def test_out_of_bag_predictions_only_use_unseen_trees(data) -> None:
    x, y, _, _ = data
    forest = RandomForestRegressor(n_estimators=30, random_state=1).fit(x, y)
    covered = np.isfinite(forest.oob_prediction_)
    # Each row is out of bag with probability about (1 - 1/n)^n ~ 0.37 per tree.
    assert covered.mean() > 0.99
    oob_error = np.mean((forest.oob_prediction_[covered] - y[covered]) ** 2)
    train_error = np.mean((forest.predict(x) - y) ** 2)
    assert oob_error > train_error


def test_forest_classifier_probabilities_are_tree_vote_averages(data) -> None:
    x, y, queries, _ = data
    labels = (y > 0).astype(int)
    forest = RandomForestClassifier(n_estimators=20, random_state=0).fit(x, labels)
    manual = np.mean([tree.predict(queries) for tree in forest.estimators_], axis=0)
    np.testing.assert_allclose(forest.predict_proba(queries)[:, 1], manual)
    assert forest.feature_importances_.sum() == pytest.approx(1.0)


@pytest.mark.parametrize(("rate", "depth"), [(0.1, 2), (0.3, 3), (1.0, 1)])
def test_boosting_regressor_agrees_with_trusted_reference(data, rate, depth) -> None:
    x, y, queries, _ = data
    ours = GradientBoostingRegressor(
        n_estimators=40, learning_rate=rate, max_depth=depth, min_samples_leaf=5
    ).fit(x, y)
    reference = ReferenceBoostRegressor(
        n_estimators=40,
        learning_rate=rate,
        max_depth=depth,
        min_samples_leaf=5,
        random_state=0,
    ).fit(x, y)
    np.testing.assert_allclose(ours.predict(queries), reference.predict(queries))


# Log-loss residuals y - p take few distinct values, so deeper trees can meet
# exactly tied splits that the reference breaks by a random feature order.
# Exact agreement is checked at depth 2, where these data have no ties.
@pytest.mark.parametrize("rate", [0.1, 0.5])
def test_boosting_classifier_agrees_with_trusted_reference(data, rate) -> None:
    x, y, queries, _ = data
    labels = (y > 0).astype(int)
    ours = GradientBoostingClassifier(
        n_estimators=30, learning_rate=rate, max_depth=2, min_samples_leaf=5
    ).fit(x, labels)
    reference = ReferenceBoostClassifier(
        n_estimators=30,
        learning_rate=rate,
        max_depth=2,
        min_samples_leaf=5,
        random_state=0,
    ).fit(x, labels)
    np.testing.assert_allclose(
        ours.predict_proba(queries), reference.predict_proba(queries), atol=1e-10
    )


def test_classifier_leaves_hold_one_newton_step(data) -> None:
    x, y, _, _ = data
    labels = (y > 0).astype(float)
    model = GradientBoostingClassifier(n_estimators=1, max_depth=3).fit(x, labels)
    tree = model.estimators_[0]
    p = 1.0 / (1.0 + np.exp(-model.init_))
    leaves = tree.apply(x)
    for leaf in np.unique(leaves):
        rows = leaves == leaf
        expected = (labels[rows] - p).sum() / (rows.sum() * p * (1 - p))
        assert tree.value_[leaf] == pytest.approx(expected)


@pytest.mark.parametrize(
    "factory", [GradientBoostingRegressor, GradientBoostingClassifier]
)
def test_training_loss_never_increases_at_full_sample(data, factory) -> None:
    x, y, _, _ = data
    target = (y > 0).astype(int) if factory is GradientBoostingClassifier else y
    model = factory(n_estimators=50, learning_rate=0.2).fit(x, target)
    assert np.all(np.diff(model.train_loss_) <= 1e-12)


def test_initial_scores_are_the_mean_and_base_rate_log_odds(data) -> None:
    x, y, _, _ = data
    labels = (y > 1.0).astype(int)
    assert GradientBoostingRegressor(n_estimators=1).fit(x, y).init_ == pytest.approx(
        y.mean()
    )
    rate = labels.mean()
    model = GradientBoostingClassifier(n_estimators=1).fit(x, labels)
    assert model.init_ == pytest.approx(np.log(rate / (1 - rate)))


def test_staged_scores_end_at_the_final_prediction(data) -> None:
    x, y, queries, _ = data
    model = GradientBoostingRegressor(n_estimators=10).fit(x, y)
    stages = list(model.staged_decision_function(queries))
    assert len(stages) == 10
    np.testing.assert_allclose(stages[-1], model.predict(queries))


def test_stochastic_boosting_is_reproducible(data) -> None:
    x, y, queries, _ = data
    first = GradientBoostingRegressor(subsample=0.5, random_state=2).fit(x, y)
    second = GradientBoostingRegressor(subsample=0.5, random_state=2).fit(x, y)
    np.testing.assert_array_equal(first.predict(queries), second.predict(queries))


@pytest.mark.parametrize(
    ("factory", "parameters"),
    [
        (RandomForestRegressor, {"n_estimators": 0}),
        (RandomForestRegressor, {"max_features": "log2"}),
        (GradientBoostingRegressor, {"learning_rate": 0.0}),
        (GradientBoostingRegressor, {"learning_rate": 1.5}),
        (GradientBoostingRegressor, {"subsample": 0.0}),
        (GradientBoostingRegressor, {"max_depth": -1}),
    ],
)
def test_rejects_invalid_parameters(factory, parameters) -> None:
    with pytest.raises(ValueError):
        factory(**parameters)


def test_rejects_bad_inputs_and_use_before_fit(data) -> None:
    x, y, _, _ = data
    with pytest.raises(RuntimeError, match="fit must be called"):
        RandomForestRegressor().predict(x)
    with pytest.raises(RuntimeError, match="fit must be called"):
        GradientBoostingRegressor().predict(x)
    with pytest.raises(ValueError, match="binary"):
        GradientBoostingClassifier().fit(x, y)
    with pytest.raises(ValueError, match="both classes"):
        GradientBoostingClassifier().fit(x, np.ones(300, dtype=int))
    model = GradientBoostingRegressor(n_estimators=2).fit(x, y)
    with pytest.raises(ValueError, match="expected 5 features"):
        model.predict(x[:, :4])


def test_registry_and_cross_validated_tasks() -> None:
    config = load_config(ROOT / "configs" / "ames_fixture.toml")
    dataset = load_project_dataset(config)
    cases = (
        ("regression", "random_forest_regressor", False),
        ("regression", "gradient_boosting_regressor", False),
        ("classification", "random_forest_classifier", True),
        ("classification", "gradient_boosting_classifier", True),
    )
    for task_name, name, probability in cases:
        task = dataset.tasks[task_name]
        folds = cross_validate(
            dataset,
            config,
            task_name=task_name,
            fit_predict=model_fit_predict(
                lambda name=name: create_student_algorithm(
                    name, n_estimators=10, random_state=0
                ),
                task.feature_columns,
                task.target_column,
                probability=probability,
            ),
        )
        assert all(np.isfinite(value) for value in summarize(folds).values())
