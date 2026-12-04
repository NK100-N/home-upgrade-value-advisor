"""Ridge linear regression solved exactly from the normal equations.

Mathematical contract
---------------------
Given features X (n rows, p columns) and targets y (length n), fit the affine
predictor y_hat = X w + b by minimizing

    L(w, b) = ||y - X w - b||^2 + alpha * ||w||^2,      alpha >= 0.

The intercept b is not penalized. Centering removes it: with training means
x_bar and y_bar, Xc = X - x_bar and yc = y - y_bar, the minimizer solves

    (Xc^T Xc + alpha I) w = Xc^T yc,      b = y_bar - x_bar . w.

For alpha > 0 the matrix is positive definite, so the solution is unique even
when columns are collinear (for example, first- and second-floor area summing
to living area). At alpha = 0 this is ordinary least squares, solved with a
least-squares routine that tolerates rank deficiency.

When ``standardize`` is True, columns are scaled to unit variance before
fitting, so one alpha penalizes every feature on the same scale. Coefficients
are reported on the original feature scale.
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


class RidgeRegression:
    """Closed-form L2-penalized least squares with an unpenalized intercept.

    Parameters
    ----------
    alpha
        Nonnegative penalty strength. ``0`` gives ordinary least squares.
    standardize
        Scale features to unit variance (training statistics) before fitting.

    Attributes
    ----------
    coef_
        Weights on the original feature scale, shape ``(p,)``.
    intercept_
        Intercept on the original scale.
    n_features_in_
        Number of features seen during ``fit``.
    """

    def __init__(self, *, alpha: float = 1.0, standardize: bool = True) -> None:
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be a finite nonnegative number")
        self.alpha = float(alpha)
        self.standardize = bool(standardize)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Solve the penalized normal equations for the training data."""

        x = check_features(features)
        y = check_targets(targets, x.shape[0])
        scaler = Standardizer().fit(x) if self.standardize else None
        z = scaler.transform(x) if scaler else x

        z_mean = z.mean(axis=0)
        y_mean = float(y.mean())
        z_centered = z - z_mean
        y_centered = y - y_mean
        if self.alpha > 0:
            gram = z_centered.T @ z_centered + self.alpha * np.eye(z.shape[1])
            weights = np.linalg.solve(gram, z_centered.T @ y_centered)
        else:
            weights = np.linalg.lstsq(z_centered, y_centered, rcond=None)[0]
        intercept = y_mean - float(z_mean @ weights)

        if scaler:
            # Map z = (x - m) / s back to x: w_x = w_z / s, b_x = b_z - m . w_x.
            weights = weights / scaler.scale_
            intercept = intercept - float(scaler.mean_ @ weights)
        self.coef_ = weights
        self.intercept_ = intercept
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return X w + b for each row."""

        check_fitted(self, "coef_")
        x = check_prediction_features(features, self.n_features_in_)
        return x @ self.coef_ + self.intercept_


def ridge_objective(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    weights: NDArray[np.float64],
    intercept: float,
    alpha: float,
) -> float:
    """Return the ridge objective ||y - X w - b||^2 + alpha * ||w||^2."""

    residual = y - x @ weights - intercept
    return float(residual @ residual + alpha * weights @ weights)


def ridge_gradient(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    weights: NDArray[np.float64],
    intercept: float,
    alpha: float,
) -> tuple[NDArray[np.float64], float]:
    """Return the gradient (dL/dw, dL/db) of the ridge objective.

    With residual r = y - X w - b: dL/dw = -2 X^T r + 2 alpha w and
    dL/db = -2 sum(r). Both vanish at the fitted solution.
    """

    residual = y - x @ weights - intercept
    return -2.0 * x.T @ residual + 2.0 * alpha * weights, float(-2.0 * residual.sum())


class LinearRegression:
    """Ordinary least squares, solved exactly or by batch gradient descent.

    Minimizes the mean squared error

        J(w, b) = (1 / 2n) ||y - X w - b||^2,

    whose gradient is dJ/dw = -(1/n) X^T r and dJ/db = -(1/n) sum(r), with
    residual r = y - X w - b. Setting the gradient to zero gives the normal
    equations X_c^T X_c w = X_c^T y_c on centered data. That is ridge
    regression with alpha = 0, so ``solver="exact"`` uses the same
    rank-tolerant least-squares path as :class:`RidgeRegression`.

    ``solver="gradient_descent"`` iterates w <- w - eta * dJ/dw on standardized
    features, where J is convex and a fixed step eta < 2 / lambda_max(X^T X / n)
    converges to the same minimizer. It stops when the gradient's infinity
    norm falls below ``tol``. The loss history is kept in ``loss_curve_``.

    Parameters
    ----------
    solver
        ``"exact"`` or ``"gradient_descent"``.
    learning_rate
        Step size eta for gradient descent.
    max_iter
        Iteration cap for gradient descent.
    tol
        Gradient tolerance for gradient descent.

    Attributes
    ----------
    coef_, intercept_
        Parameters on the original feature scale.
    n_iter_
        Gradient-descent iterations used (0 for the exact solver).
    converged_
        Whether gradient descent met ``tol`` (True for the exact solver).
    """

    def __init__(
        self,
        *,
        solver: str = "exact",
        learning_rate: float = 0.1,
        max_iter: int = 10_000,
        tol: float = 1e-8,
    ) -> None:
        if solver not in ("exact", "gradient_descent"):
            raise ValueError("solver must be 'exact' or 'gradient_descent'")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a finite positive number")
        if int(max_iter) < 1:
            raise ValueError("max_iter must be at least 1")
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be a finite positive number")
        self.solver = solver
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Estimate the weights and intercept that minimize squared error."""

        x = check_features(features)
        y = check_targets(targets, x.shape[0])
        self.n_features_in_ = x.shape[1]
        if self.solver == "exact":
            exact = RidgeRegression(alpha=0.0, standardize=False).fit(x, y)
            self.coef_, self.intercept_ = exact.coef_, exact.intercept_
            self.n_iter_, self.converged_, self.loss_curve_ = 0, True, []
            return self

        scaler = Standardizer().fit(x)
        z = scaler.transform(x)
        rows = z.shape[0]
        weights, intercept = np.zeros(z.shape[1]), 0.0
        self.loss_curve_ = []
        self.converged_ = False
        iteration = 0
        for _ in range(self.max_iter):
            iteration += 1
            residual = y - z @ weights - intercept
            self.loss_curve_.append(float(residual @ residual) / (2 * rows))
            grad_w = -(z.T @ residual) / rows
            grad_b = -float(residual.sum()) / rows
            if max(np.abs(grad_w).max(), abs(grad_b)) <= self.tol:
                self.converged_ = True
                break
            weights = weights - self.learning_rate * grad_w
            intercept = intercept - self.learning_rate * grad_b
            if not np.isfinite(weights).all():
                raise FloatingPointError(
                    "gradient descent diverged; lower learning_rate"
                )
        self.n_iter_ = iteration
        self.coef_ = weights / scaler.scale_
        self.intercept_ = intercept - float(scaler.mean_ @ self.coef_)
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return X w + b for each row."""

        check_fitted(self, "coef_")
        x = check_prediction_features(features, self.n_features_in_)
        return x @ self.coef_ + self.intercept_
