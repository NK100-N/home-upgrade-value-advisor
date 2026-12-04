# Student algorithms

Every course algorithm in this project is implemented here from scratch with
NumPy. scikit-learn is never called from this package. It appears only in the
tests and notebooks, as a labeled reference.

| Module | Classes and functions | Method |
| --- | --- | --- |
| `linear.py` | `LinearRegression`, `RidgeRegression`, `ridge_objective`, `ridge_gradient` | Least squares, solved exactly (normal equations) or by batch gradient descent; ridge with an unpenalized intercept |
| `logistic.py` | `LogisticRegression`, `sigmoid`, `logistic_objective`, `logistic_gradient` | L2-penalized log-loss minimized by damped Newton steps |
| `neighbors.py` | `KNeighborsRegressor`, `KNeighborsClassifier` | Standardized Euclidean neighbors, uniform or inverse-distance weights; `kneighbors` returns comparables |
| `tree.py` | `DecisionTreeRegressor`, `DecisionTreeClassifier`, `best_split` | CART with an O(n) prefix-sum split search; squared error equals Gini for 0/1 labels |
| `ensemble.py` | `RandomForest*`, `GradientBoosting*` | Bagging with per-node feature sampling and out-of-bag predictions; gradient boosting with Newton leaves for log-loss |
| `svm.py` | `SupportVectorClassifier`, `smo_solve`, `kernel_matrix` | Soft-margin dual solved by SMO (LIBSVM-style working-set selection); linear and RBF kernels; Platt probabilities |
| `neural.py` | `MLPRegressor`, `forward`, `loss_and_gradients` | ReLU network, backpropagation, Adam, L2 penalty, early stopping |
| `decomposition.py` | `PCA` | SVD of the standardized matrix; explained variance; reconstruction error |
| `clustering.py` | `KMeans`, `kmeans_plus_plus`, `lloyd` | k-means++ seeding, Lloyd iterations, restarts |
| `density.py` | `DBSCAN`, `k_distance`, `radius_neighborhoods` | Core, border and noise points; deterministic expansion; block-wise neighborhoods |
| `_validation.py` | `check_*` helpers, `Standardizer` | Shared input checks and training-statistics scaling |

**Contract.** Each module docstring states the mathematical objective and the
algorithm. Each public class:
- validates its constructor arguments and its inputs, raising `ValueError` with a specific message;
- raises `RuntimeError("fit must be called ...")` if used before fitting;
- stores fitted state in trailing-underscore attributes such as `coef_` and `labels_`;
- takes a `random_state` wherever randomness enters.

Estimators are created by name through `dsm_project.algorithms.registry`
(`create_student_algorithm("gradient_boosting_regressor", ...)`). That keeps
configurations, experiments, and saved bundles tied to registered student code.

Tests live in `tests/test_student_*.py`. They cover hand-computable cases,
gradient checks against finite differences, invalid inputs and unfitted use,
shapes and output contracts, determinism, and agreement with scikit-learn.
