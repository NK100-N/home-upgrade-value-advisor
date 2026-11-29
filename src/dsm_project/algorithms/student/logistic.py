"""L2-penalized binary logistic regression fitted by Newton's method.

Mathematical contract
---------------------
For labels y_i in {0, 1} and rows x_i, model the positive-class probability as

    p_i = sigmoid(x_i . w + b),      sigmoid(t) = 1 / (1 + exp(-t)),

and minimize the penalized negative log-likelihood (the intercept b is not
penalized)

    L(w, b) = -sum_i [y_i log p_i + (1 - y_i) log(1 - p_i)] + (alpha / 2) ||w||^2.

Writing theta = (b, w) and the augmented rows a_i = (1, x_i), the gradient and
Hessian are

    g = A^T (p - y) + alpha * P theta,
    H = A^T diag(p (1 - p)) A + alpha * P,

where P is the identity with a zero in the intercept position. L is convex,
and strictly convex when alpha > 0, so Newton steps theta <- theta - H^{-1} g
converge to the unique minimizer. Each step is damped by backtracking until L
decreases, which keeps the iteration stable when classes are nearly separable.

The loss is evaluated as sum log(1 + exp(t)) - y t with a numerically stable
log-sum-exp, so large margins neither overflow nor produce log(0).
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dsm_project.algorithms.student._validation import (
    Standardizer,
    check_binary_labels,
    check_features,
    check_fitted,
    check_prediction_features,
)


def sigmoid(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return 1 / (1 + exp(-t)) without overflow for large |t|."""

    out = np.empty_like(scores, dtype=float)
    positive = scores >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-scores[positive]))
    exp_t = np.exp(scores[~positive])
    out[~positive] = exp_t / (1.0 + exp_t)
    return out


def logistic_objective(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    weights: NDArray[np.float64],
    intercept: float,
    alpha: float,
) -> float:
    """Return the penalized negative log-likelihood L(w, b)."""

    scores = x @ weights + intercept
    # log(1 + exp(t)) computed as logaddexp(0, t).
    loss = np.logaddexp(0.0, scores) - y * scores
    return float(loss.sum() + 0.5 * alpha * weights @ weights)


def logistic_gradient(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    weights: NDArray[np.float64],
    intercept: float,
    alpha: float,
) -> tuple[NDArray[np.float64], float]:
    """Return (dL/dw, dL/db) = (X^T (p - y) + alpha w, sum(p - y))."""

    residual = sigmoid(x @ weights + intercept) - y
    return x.T @ residual + alpha * weights, float(residual.sum())


class LogisticRegression:
    """Binary logistic regression with an unpenalized intercept.

    Parameters
    ----------
    alpha
        Nonnegative L2 penalty strength on the weights.
    standardize
        Scale features to unit variance (training statistics) before fitting.
    max_iter
        Maximum number of Newton iterations.
    tol
        Stop when the infinity norm of the gradient falls below ``tol`` times
        the number of training rows.

    Attributes
    ----------
    coef_, intercept_
        Parameters on the original feature scale.
    n_iter_
        Newton iterations used.
    converged_
        Whether the gradient tolerance was reached.
    """

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        standardize: bool = True,
        max_iter: int = 100,
        tol: float = 1e-8,
    ) -> None:
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be a finite nonnegative number")
        if int(max_iter) < 1:
            raise ValueError("max_iter must be at least 1")
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be a finite positive number")
        self.alpha = float(alpha)
        self.standardize = bool(standardize)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def fit(self, features: ArrayLike, labels: ArrayLike) -> Self:
        """Minimize the penalized log-loss with damped Newton steps."""

        x = check_features(features)
        y = check_binary_labels(labels, x.shape[0]).astype(float)
        if np.unique(y).size < 2:
            raise ValueError("labels must contain both classes")
        scaler = Standardizer().fit(x) if self.standardize else None
        z = scaler.transform(x) if scaler else x

        rows, columns = z.shape
        augmented = np.column_stack([np.ones(rows), z])
        penalty = self.alpha * np.eye(columns + 1)
        penalty[0, 0] = 0.0
        theta = np.zeros(columns + 1)
        theta[0] = np.log(y.mean() / (1.0 - y.mean()))

        def objective(params: NDArray[np.float64]) -> float:
            return logistic_objective(z, y, params[1:], params[0], self.alpha)

        current = objective(theta)
        self.converged_ = False
        for iteration in range(1, self.max_iter + 1):
            p = sigmoid(augmented @ theta)
            gradient = augmented.T @ (p - y) + penalty @ theta
            if np.abs(gradient).max() <= self.tol * rows:
                self.converged_ = True
                iteration -= 1
                break
            curvature = p * (1.0 - p)
            hessian = (augmented * curvature[:, None]).T @ augmented + penalty
            # A tiny ridge keeps the solve defined if alpha = 0 and the data
            # are separable or rank deficient.
            hessian += 1e-10 * np.eye(columns + 1)
            step = np.linalg.solve(hessian, gradient)
            scale = 1.0
            while scale > 1e-10:
                candidate = theta - scale * step
                value = objective(candidate)
                if value <= current:
                    break
                scale *= 0.5
            theta, current = candidate, value
        self.n_iter_ = iteration

        weights, intercept = theta[1:], float(theta[0])
        if scaler:
            weights = weights / scaler.scale_
            intercept = intercept - float(scaler.mean_ @ weights)
        self.coef_ = weights
        self.intercept_ = intercept
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = x.shape[1]
        return self

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the log-odds x . w + b for each row."""

        check_fitted(self, "coef_")
        x = check_prediction_features(features, self.n_features_in_)
        return x @ self.coef_ + self.intercept_

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return an (n, 2) array of [P(y=0), P(y=1)]."""

        positive = sigmoid(self.decision_function(features))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: ArrayLike, threshold: float = 0.5) -> NDArray[np.int64]:
        """Return 1 where P(y=1) >= ``threshold``, else 0."""

        return (self.predict_proba(features)[:, 1] >= threshold).astype(np.int64)
