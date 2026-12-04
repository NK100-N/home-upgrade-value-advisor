"""Explicit registry for student-owned algorithm implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.student.clustering import KMeans
from dsm_project.algorithms.student.decomposition import PCA
from dsm_project.algorithms.student.density import DBSCAN
from dsm_project.algorithms.student.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.linear import LinearRegression, RidgeRegression
from dsm_project.algorithms.student.logistic import LogisticRegression
from dsm_project.algorithms.student.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor,
)
from dsm_project.algorithms.student.neural import MLPRegressor
from dsm_project.algorithms.student.svm import SupportVectorClassifier
from dsm_project.algorithms.student.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)

EstimatorFactory = Callable[..., Any]

# The transparent linear regressor is the completed exemplar. Students add
# reviewed implementations here; trusted-library references do not belong in
# this mapping.
STUDENT_ALGORITHMS: dict[str, EstimatorFactory] = {
    "batch_linear_regression": BatchLinearRegressor,
    "dbscan": DBSCAN,
    "decision_tree_classifier": DecisionTreeClassifier,
    "decision_tree_regressor": DecisionTreeRegressor,
    "gradient_boosting_classifier": GradientBoostingClassifier,
    "gradient_boosting_regressor": GradientBoostingRegressor,
    "kmeans": KMeans,
    "knn_classifier": KNeighborsClassifier,
    "knn_regressor": KNeighborsRegressor,
    "linear_regression": LinearRegression,
    "logistic_regression": LogisticRegression,
    "mlp_regressor": MLPRegressor,
    "pca": PCA,
    "random_forest_classifier": RandomForestClassifier,
    "random_forest_regressor": RandomForestRegressor,
    "ridge_regression": RidgeRegression,
    "svm_classifier": SupportVectorClassifier,
}


def registered_student_algorithms() -> tuple[str, ...]:
    """Return stable public names for student-owned implementations."""

    return tuple(sorted(STUDENT_ALGORITHMS))


def create_student_algorithm(name: str, **parameters: Any) -> Any:
    """Construct a registered student estimator.

    Parameters
    ----------
    name
        Stable registry name recorded in configuration and model metadata.
    **parameters
        Explicit constructor parameters for the selected estimator.

    Raises
    ------
    ValueError
        If ``name`` has not been registered as student-owned code.
    """

    try:
        factory = STUDENT_ALGORITHMS[name]
    except KeyError as error:
        choices = ", ".join(registered_student_algorithms())
        message = f"Unknown student algorithm {name!r}; choose from: {choices}"
        raise ValueError(message) from error
    return factory(**parameters)
