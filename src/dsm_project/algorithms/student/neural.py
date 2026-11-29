"""A multilayer perceptron for regression, trained by backpropagation and Adam.

Mathematical contract
---------------------
For layer widths p = d_0, d_1, ..., d_L = 1, the network computes

    h_0 = x,     h_l = relu(h_{l-1} W_l + b_l)  (l < L),     f(x) = h_{L-1} W_L + b_L,

with relu(t) = max(0, t). Training minimizes the mean squared error plus an L2
penalty on the weights (not the biases), on standardized inputs and targets:

    J = (1 / 2n) sum_i (f(x_i) - y_i)^2 + (alpha / 2n) sum_l ||W_l||_F^2.

**Backpropagation.** With output error delta_L = (f - y) / n, the chain rule
gives, layer by layer from the top,

    dJ/dW_l = h_{l-1}^T delta_l + (alpha / n) W_l,     dJ/db_l = sum_rows delta_l,
    delta_{l-1} = (delta_l W_l^T) * 1[z_{l-1} > 0],

where z is the pre-activation. ``loss_and_gradients`` returns these exactly,
and the tests compare them with finite differences.

**Optimization.** Mini-batch Adam (Kingma and Ba, 2015) with bias-corrected
first and second moments. Weights use He initialization, N(0, 2 / fan_in),
which keeps ReLU activations at a stable scale. With ``validation_fraction``
above 0, a seeded slice of the training rows is held out. Training stops
after ``patience`` epochs without improvement, and the best weights are
restored. ``loss_curve_`` and ``validation_curve_`` record the learning curves.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dsm_project.algorithms.student._validation import (
    Standardizer,
    check_features,
    check_fitted,
    check_prediction_features,
    check_targets,
)

Parameters = list[tuple[NDArray[np.float64], NDArray[np.float64]]]


def forward(
    x: NDArray[np.float64], parameters: Parameters
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """Return (output, activations, pre-activations) for a batch."""

    activations, pre_activations = [x], []
    h = x
    for layer, (weights, bias) in enumerate(parameters):
        z = h @ weights + bias
        pre_activations.append(z)
        h = z if layer == len(parameters) - 1 else np.maximum(z, 0.0)
        activations.append(h)
    return h[:, 0], activations, pre_activations


def loss_and_gradients(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    parameters: Parameters,
    alpha: float,
) -> tuple[float, Parameters]:
    """Return J and its gradient for every (W, b) by backpropagation."""

    n = y.size
    output, activations, pre_activations = forward(x, parameters)
    residual = output - y
    penalty = sum(float((w**2).sum()) for w, _ in parameters)
    loss = 0.5 * float(residual @ residual) / n + 0.5 * alpha * penalty / n
    delta = (residual / n)[:, None]
    gradients: Parameters = []
    for layer in range(len(parameters) - 1, -1, -1):
        weights, _ = parameters[layer]
        grad_w = activations[layer].T @ delta + (alpha / n) * weights
        grad_b = delta.sum(axis=0)
        gradients.append((grad_w, grad_b))
        if layer > 0:
            delta = (delta @ weights.T) * (pre_activations[layer - 1] > 0)
    return loss, gradients[::-1]


class MLPRegressor:
    """Fully connected ReLU network with one linear output.

    Parameters
    ----------
    hidden_layer_sizes
        Width of each hidden layer, for example ``(64, 32)``.
    alpha
        L2 penalty on the weights.
    learning_rate
        Adam step size.
    batch_size
        Mini-batch size (capped at the training-set size).
    max_epochs
        Maximum passes over the training rows.
    validation_fraction
        Share of training rows held out for early stopping; 0 disables it.
    patience
        Epochs without validation improvement before stopping.
    random_state
        Seed for initialization, shuffling, and the validation split.
    """

    def __init__(
        self,
        *,
        hidden_layer_sizes: tuple[int, ...] = (64, 32),
        alpha: float = 1e-3,
        learning_rate: float = 1e-3,
        batch_size: int = 64,
        max_epochs: int = 300,
        validation_fraction: float = 0.1,
        patience: int = 20,
        random_state: int | None = 0,
    ) -> None:
        sizes = tuple(hidden_layer_sizes)
        if not sizes or any(int(s) != s or s < 1 for s in sizes):
            raise ValueError("hidden_layer_sizes must be positive integers")
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be a finite nonnegative number")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a finite positive number")
        if int(batch_size) < 1 or int(max_epochs) < 1 or int(patience) < 1:
            raise ValueError("batch_size, max_epochs, and patience must be positive")
        if not 0.0 <= validation_fraction < 1.0:
            raise ValueError("validation_fraction must lie in [0, 1)")
        self.hidden_layer_sizes = tuple(int(s) for s in sizes)
        self.alpha = float(alpha)
        self.learning_rate = float(learning_rate)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.validation_fraction = float(validation_fraction)
        self.patience = int(patience)
        self.random_state = random_state

    def _initialize(self, inputs: int, rng: np.random.Generator) -> Parameters:
        widths = (inputs, *self.hidden_layer_sizes, 1)
        return [
            (
                rng.normal(scale=np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)),
                np.zeros(fan_out),
            )
            for fan_in, fan_out in zip(widths[:-1], widths[1:], strict=True)
        ]

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Train with mini-batch Adam and optional early stopping."""

        x = check_features(features)
        y = check_targets(targets, x.shape[0])
        rng = np.random.default_rng(self.random_state)
        self.x_scaler_ = Standardizer().fit(x)
        self.y_mean_ = float(y.mean())
        self.y_scale_ = float(y.std()) or 1.0
        z = self.x_scaler_.transform(x)
        t = (y - self.y_mean_) / self.y_scale_

        rows = z.shape[0]
        order = rng.permutation(rows)
        held = int(round(self.validation_fraction * rows))
        if self.validation_fraction > 0 and not 1 <= held < rows:
            raise ValueError(
                "validation_fraction leaves no training or validation rows"
            )
        valid, train = order[:held], order[held:]

        parameters = self._initialize(z.shape[1], rng)
        first = [(np.zeros_like(w), np.zeros_like(b)) for w, b in parameters]
        second = [(np.zeros_like(w), np.zeros_like(b)) for w, b in parameters]
        beta1, beta2, epsilon, step = 0.9, 0.999, 1e-8, 0
        batch = min(self.batch_size, train.size)
        self.loss_curve_: list[float] = []
        self.validation_curve_: list[float] = []
        best_loss, best_parameters, stale = np.inf, parameters, 0

        for _ in range(self.max_epochs):
            shuffled = rng.permutation(train)
            epoch_loss = 0.0
            for start in range(0, shuffled.size, batch):
                rows_in_batch = shuffled[start : start + batch]
                loss, gradients = loss_and_gradients(
                    z[rows_in_batch], t[rows_in_batch], parameters, self.alpha
                )
                epoch_loss += loss * rows_in_batch.size
                step += 1
                updated = []
                for k, ((w, b), (gw, gb)) in enumerate(
                    zip(parameters, gradients, strict=True)
                ):
                    moments = []
                    for value, grad, m, v in (
                        (w, gw, first[k][0], second[k][0]),
                        (b, gb, first[k][1], second[k][1]),
                    ):
                        m = beta1 * m + (1 - beta1) * grad
                        v = beta2 * v + (1 - beta2) * grad**2
                        m_hat = m / (1 - beta1**step)
                        v_hat = v / (1 - beta2**step)
                        value = value - self.learning_rate * m_hat / (
                            np.sqrt(v_hat) + epsilon
                        )
                        moments.append((value, m, v))
                    (w, mw, vw), (b, mb, vb) = moments
                    first[k], second[k] = (mw, mb), (vw, vb)
                    updated.append((w, b))
                parameters = updated
            self.loss_curve_.append(epoch_loss / shuffled.size)
            if held:
                output, _, _ = forward(z[valid], parameters)
                valid_loss = 0.5 * float(np.mean((output - t[valid]) ** 2))
                self.validation_curve_.append(valid_loss)
                if valid_loss < best_loss - 1e-6:
                    best_loss, best_parameters, stale = valid_loss, parameters, 0
                else:
                    stale += 1
                    if stale >= self.patience:
                        break
            else:
                best_parameters = parameters
        self.parameters_ = best_parameters
        self.n_epochs_ = len(self.loss_curve_)
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return predictions on the original target scale."""

        check_fitted(self, "parameters_")
        x = check_prediction_features(features, self.n_features_in_)
        output, _, _ = forward(self.x_scaler_.transform(x), self.parameters_)
        return output * self.y_scale_ + self.y_mean_
