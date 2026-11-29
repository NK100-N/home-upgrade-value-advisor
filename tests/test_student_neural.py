"""Gradient, differential, and boundary tests for the student neural network."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.neural_network import MLPRegressor as ReferenceMLP

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.neural import (
    MLPRegressor,
    forward,
    loss_and_gradients,
)
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.evaluation import cross_validate, model_fit_predict, summarize

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3))
    y = np.sin(x[:, 0]) + 0.5 * x[:, 1] ** 2 - x[:, 2] + rng.normal(scale=0.1, size=400)
    return x, y


def _random_network(rng, widths):
    return [
        (rng.normal(size=(a, b)), rng.normal(size=b))
        for a, b in zip(widths[:-1], widths[1:], strict=True)
    ]


def test_backpropagation_matches_finite_differences() -> None:
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(12, 3)), rng.normal(size=12)
    parameters = _random_network(rng, (3, 5, 4, 1))
    _, gradients = loss_and_gradients(x, y, parameters, alpha=0.3)
    step = 1e-6
    for layer, (weights, bias) in enumerate(parameters):
        for array, analytic in (
            (weights, gradients[layer][0]),
            (bias, gradients[layer][1]),
        ):
            for index in np.ndindex(array.shape):
                original = array[index]
                array[index] = original + step
                upper, _ = loss_and_gradients(x, y, parameters, 0.3)
                array[index] = original - step
                lower, _ = loss_and_gradients(x, y, parameters, 0.3)
                array[index] = original
                numeric = (upper - lower) / (2 * step)
                assert analytic[index] == pytest.approx(numeric, rel=1e-4, abs=1e-8)


def test_forward_pass_matches_trusted_network_with_copied_weights(data) -> None:
    x, y = data
    reference = ReferenceMLP(hidden_layer_sizes=(6, 4), max_iter=20, random_state=0)
    reference.fit(x, y)
    parameters = list(zip(reference.coefs_, reference.intercepts_, strict=True))
    output, _, _ = forward(x, parameters)
    np.testing.assert_allclose(output, reference.predict(x), rtol=1e-10)


def test_one_hidden_unit_network_can_represent_relu() -> None:
    x = np.linspace(-2, 2, 9)[:, None]
    parameters = [
        (np.array([[1.0]]), np.array([0.0])),
        (np.array([[2.0]]), np.array([1.0])),
    ]
    output, _, _ = forward(x, parameters)
    np.testing.assert_allclose(output, 2 * np.maximum(x[:, 0], 0) + 1)


def test_training_reduces_loss_and_fits_a_nonlinear_signal(data) -> None:
    x, y = data
    model = MLPRegressor(hidden_layer_sizes=(32,), max_epochs=200, random_state=0)
    model.fit(x, y)
    assert model.loss_curve_[-1] < 0.2 * model.loss_curve_[0]
    linear_residual = (
        y
        - np.c_[x, np.ones(400)]
        @ np.linalg.lstsq(np.c_[x, np.ones(400)], y, rcond=None)[0]
    )
    assert np.mean((model.predict(x) - y) ** 2) < 0.5 * np.mean(linear_residual**2)


def test_early_stopping_restores_the_best_validation_weights(data) -> None:
    x, y = data
    model = MLPRegressor(
        hidden_layer_sizes=(64, 64), alpha=0.0, max_epochs=400, patience=5
    ).fit(x[:80], y[:80])
    assert model.n_epochs_ < 400
    assert len(model.validation_curve_) == model.n_epochs_
    best = int(np.argmin(model.validation_curve_))
    assert model.n_epochs_ - 1 - best >= 5


def test_penalty_shrinks_weights(data) -> None:
    x, y = data
    norms = []
    for alpha in (0.0, 10.0, 100.0):
        model = MLPRegressor(
            hidden_layer_sizes=(16,), alpha=alpha, max_epochs=60, validation_fraction=0
        ).fit(x, y)
        norms.append(sum(float((w**2).sum()) for w, _ in model.parameters_))
    assert norms[0] > norms[1] > norms[2]


def test_training_is_reproducible_for_a_seed(data) -> None:
    x, y = data
    first = MLPRegressor(max_epochs=5, random_state=3).fit(x, y).predict(x)
    second = MLPRegressor(max_epochs=5, random_state=3).fit(x, y).predict(x)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(
    "parameters",
    [
        {"hidden_layer_sizes": ()},
        {"hidden_layer_sizes": (0,)},
        {"alpha": -1.0},
        {"learning_rate": 0.0},
        {"batch_size": 0},
        {"validation_fraction": 1.0},
    ],
)
def test_rejects_invalid_parameters(parameters) -> None:
    with pytest.raises(ValueError):
        MLPRegressor(**parameters)


def test_rejects_bad_inputs_and_use_before_fit(data) -> None:
    x, y = data
    with pytest.raises(RuntimeError, match="fit must be called"):
        MLPRegressor().predict(x)
    with pytest.raises(ValueError, match="one value per observation"):
        MLPRegressor().fit(x, y[:-1])
    model = MLPRegressor(max_epochs=2).fit(x, y)
    with pytest.raises(ValueError, match="expected 3 features"):
        model.predict(x[:, :2])


def test_registry_and_cross_validated_price_task() -> None:
    assert isinstance(create_student_algorithm("mlp_regressor"), MLPRegressor)
    config = load_config(ROOT / "configs" / "ames_fixture.toml")
    dataset = load_project_dataset(config)
    task = dataset.tasks["regression"]
    folds = cross_validate(
        dataset,
        config,
        task_name="regression",
        fit_predict=model_fit_predict(
            lambda: MLPRegressor(hidden_layer_sizes=(8,), max_epochs=30),
            task.feature_columns,
            task.target_column,
            log_target=True,
        ),
    )
    assert np.isfinite(summarize(folds)["rmse_mean"])
