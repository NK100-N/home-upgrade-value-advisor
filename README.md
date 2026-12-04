# Home Upgrade Value Advisor

A homeowner describes their house and picks a renovation, such as raising
kitchen quality from Typical to Excellent or adding a bathroom. The advisor
estimates the home's sale value before and after the upgrade, gives the
difference with an uncertainty range, and shows the comparable sales behind the
estimate.

Underneath is a machine-learning package written from scratch for Rice
University CMOR 438 / INDE 577 (Fall 2026). It covers linear and logistic
regression, k-nearest neighbors, CART trees, random forests, gradient
boosting, a neural network, SVMs, PCA, k-means, and DBSCAN. Every algorithm is
tested against hand-computed cases and against scikit-learn, and every one is
taught in an applied case-study notebook on the Ames, Iowa housing data.

> **Scope.** Estimates are associations learned from Ames, Iowa home sales,
> 2006–2010. They are not causal guarantees, not appraisals, and not valid for
> other markets or current prices without retraining. See
> [Known limitations](#known-limitations).

## Goals

1. **Scientific.** How well do a home's recorded attributes predict its price?
   Do flexible nonlinear models beat regularized linear ones? Is "selling above
   the neighborhood's typical price" a linear or a complex boundary? Do homes
   form natural types?
2. **Practical.** Give a homeowner an honest, uncertainty-aware answer to
   "which upgrade is associated with the largest change in value for *my*
   house?", with the evidence visible.
3. **Engineering.** Turn the course algorithms into a tested, documented,
   reproducible package with CI, an API, a web form, and a container.

## Quick start

Requires Git and [uv](https://docs.astral.sh/uv/) (which installs the pinned
Python). From the repository root:

```bash
uv sync --locked                       # exact, locked dependencies into .venv
uv run python scripts/setup_project.py # registers the "DSM Project" notebook kernel
uv run python scripts/download_ames.py # Ames data into data/local/, checksum-verified
```

**Try the product without installing anything:** download
[`docs/demo/index.html`](docs/demo/index.html) and open it in a browser. It
runs the selected model in the page (see [`docs/demo/`](docs/demo/README.md)).

**Run the full service** (API plus web form at http://127.0.0.1:8000):

```bash
uv run dsm-project --config configs/ames.toml promote   # builds artifacts/advisor (about 4 minutes)
uv run dsm-project serve-advisor
```

## Running tests and checks

```bash
uv run ruff check src tests scripts   # lint
uv run pytest -q                      # unit, differential, API, and notebook tests
uv run python scripts/smoke_test.py   # end-to-end path on the constructed fixture
```

The tests need no private data. They run on `data/fixtures/ames_constructed.tsv`,
a small file whose values are all invented. GitHub Actions
([`.github/workflows/quality.yml`](.github/workflows/quality.yml)) runs the same
steps from a clean environment on every push and pull request. A second
workflow builds and health-checks the Docker image.

## Notebooks

The case studies live in [`notebooks/`](notebooks/). Open the repository folder
in VS Code (Python and Jupyter extensions) or with `uv run --with jupyterlab jupyter lab`, and select the **DSM Project**
kernel. Each notebook reads the real data from `data/local/` (run the download
script first) and imports every model from `src/`. The committed copies include
their outputs, so they can be read on GitHub without running anything.

| Notebook | Question | Algorithms |
| --- | --- | --- |
| [01 – Price](notebooks/01-price-linear-vs-nonlinear.ipynb) | How well do attributes predict price, and does nonlinearity help? | linear regression (exact and gradient descent), ridge, k-nearest neighbors, decision tree, random forest, gradient boosting, neural network |
| [02 – Neighborhood premium](notebooks/02-premium-classification.ipynb) | Does a home sell above its neighborhood's median, and is the boundary linear? | logistic regression, linear and RBF SVMs, k-nearest neighbors, decision tree, random forest, gradient boosting |
| [03 – Segments and unusual homes](notebooks/03-home-segments-pca-kmeans-dbscan.ipynb) | Are there stable kinds of homes, and which homes are unusual? | PCA, k-means, DBSCAN |
| [04 – Final test and upgrades](notebooks/04-final-test-and-upgrades.ipynb) | How do the frozen selections do on 2010 sales, and how stable are upgrade estimates? | the selected gradient boosting and logistic regression |

CI re-executes every project notebook on the fixture
(`tests/test_project_notebooks.py`) and checks that each has the full case-study
structure.

## Algorithm map

| Required algorithm | Implementation (`src/dsm_project/algorithms/student/`) | Registry name | Tests | Notebook |
| --- | --- | --- | --- | --- |
| Linear regression | `linear.py`: `LinearRegression`, `RidgeRegression` | `linear_regression`, `ridge_regression` | `test_student_dbscan_linear.py`, `test_student_ridge.py` | 01 |
| Logistic regression | `logistic.py`: `LogisticRegression` | `logistic_regression` | `test_student_logistic.py` | 02 |
| Neural network | `neural.py`: `MLPRegressor` | `mlp_regressor` | `test_student_neural.py` | 01 |
| k-nearest neighbors | `neighbors.py`: `KNeighborsRegressor`, `KNeighborsClassifier` | `knn_regressor`, `knn_classifier` | `test_student_knn.py` | 01, 02 |
| Classification and regression trees | `tree.py`: `DecisionTreeRegressor`, `DecisionTreeClassifier` | `decision_tree_*` | `test_student_tree.py` | 01, 02 |
| Random forests | `ensemble.py`: `RandomForestRegressor`, `RandomForestClassifier` | `random_forest_*` | `test_student_ensemble.py` | 01, 02 |
| Additional ensemble: gradient boosting | `ensemble.py`: `GradientBoostingRegressor`, `GradientBoostingClassifier` | `gradient_boosting_*` | `test_student_ensemble.py` | 01, 02, 04 |
| PCA | `decomposition.py`: `PCA` | `pca` | `test_student_unsupervised.py` | 03 |
| k-means | `clustering.py`: `KMeans` | `kmeans` | `test_student_unsupervised.py` | 03 |
| DBSCAN | `density.py`: `DBSCAN`, `k_distance` | `dbscan` | `test_student_dbscan_linear.py` | 03 |
| *(extra)* Support vector machine | `svm.py`: `SupportVectorClassifier` (SMO; linear and RBF kernels) | `svm_classifier` | `test_student_svm.py` | 02 |

Every estimator follows one contract:
- `fit` / `predict`, plus `predict_proba` for classifiers and `transform` for PCA;
- the mathematical objective is written in the module docstring;
- NumPy-style docstrings and type hints;
- inputs validated with clear errors, and an error if used before fitting;
- seeded randomness (`random_state`);
- fitted state in trailing-underscore attributes.

scikit-learn appears only in tests and notebooks, as a labeled reference.

## Package organization

```text
src/dsm_project/
├── algorithms/
│   ├── student/        # the from-scratch course algorithms (table above)
│   ├── registry.py     # STUDENT_ALGORITHMS: the only way experiments create models
│   └── linear.py, baselines.py   # template exemplar and reference baselines
├── data/               # Ames adapter (filters, encoding, tasks), time split, k-fold indices
├── evaluation/         # cross-validation, baselines, out-of-fold predictions, unsupervised evidence
├── experiments/        # candidate grids, the selection rule, the single final-test opening
├── product/            # UpgradeAdvisor: before/after values, intervals, comparables, range flags
├── service/            # FastAPI app and web form for the advisor
├── artifacts/, monitoring/   # bundle save/load, JSON logging
└── cli.py              # dsm-project: baselines, select, final-test, promote, serve-advisor
```

Other folders:
- `configs/`: the real-data and fixture configurations, including the candidate grids.
- `scripts/`: data download, fixture build, smoke test, and the web-demo build.
- `reports/`: committed selection and final-test evidence (aggregate metrics only).
- `web/`: the browser demo's template and JavaScript engine.
- `examples/`: the course's reference notebooks, from the template.

## Data

- **Source.** De Cock, D. (2011). "Ames, Iowa: Alternative to the Boston
  Housing Data as an End of Semester Regression Project." *Journal of
  Statistics Education* 19(3). Compiled from Ames, Iowa Assessor's Office
  records: 2,930 residential sales, 2006–July 2010.
- **Download.** `uv run python scripts/download_ames.py` fetches the file from
  the JSE archive into the git-ignored `data/local/` and verifies its SHA-256
  checksum. See [`data/README.md`](data/README.md).
- **License.** None is stated in the published documentation; the data are
  distributed for teaching. The raw file is therefore **not committed**.
  Committed outputs contain aggregates and fitted parameters only.
- **Population and filters.**
  - Normal sales of residential-zoned homes with at most 4,000 sq ft of living area: 2,396 sales.
  - **Development:** 2006–2009 (2,095 sales), used for all fitting and model choice with 5-fold cross-validation.
  - **Final test:** the 301 sales from 2010, sealed, scored once by `dsm-project final-test`.
  - Rules that depend on the data (neighborhood pooling, the premium label) use development sales only.

  Full details are in the [dataset card](docs/DATASET_CARD.md).

## Results

The selection rule comes from the product contract. Take the best
cross-validated mean, then prefer the simplest model within one fold standard
deviation of it. The evidence is in [`reports/`](reports/).

| Task | Selected model | Cross-validated (2006–2009) | **Final test (2010, opened once)** | Baseline on 2010 |
| --- | --- | --- | --- | --- |
| Price (RMSE) | gradient boosting, 600 trees | \$17,755 ± 2,510 | **\$17,572** (95% CI \$15,296–\$19,853) | neighborhood median: \$47,186 |
| Premium (balanced accuracy) | logistic regression, α = 1 | 0.858 ± 0.019 | **0.866** (95% CI 0.827–0.903), ROC AUC 0.942 | base rate: 0.500 |

- **Price range.** The advisor's 90% price range covered **89.4%** of 2010 sales, and the misses split evenly above and below.
- **Model choice.** On price, the neural network had the best cross-validated mean (\$17,077 ± 1,770). The one-SD rule promoted the simpler gradient boosting. Notebook 04 shows that boosting's per-home upgrade estimates are also far less erratic.
- **Segments.** Only k = 2–3 k-means partitions are stable (bootstrap ARI ≥ 0.96). DBSCAN finds a single dense region plus about 1–4% unusual homes, so Ames homes form a continuum, not distinct types.

The 2010 test was opened once, by `dsm-project final-test`, after the
selections were committed (`reports/selection.json`, 2026-11-29). The
command refuses to run a second time. Notebook 04 reproduces the committed
numbers exactly.

## Known limitations

- **Association, not causation.** A difference in estimated value means homes
  with that attribute sold for more, holding the other recorded attributes
  fixed. It does not show that renovating would add that value.
- **One city, one period.** Ames, Iowa, 2006–2010. The dollars are not today's
  prices, and other markets would need retraining.
- **Unrecorded condition.** The largest errors are cheap homes predicted too
  high, most likely because of condition problems the records do not capture.
  Estimates are pulled toward the middle of the market.
- **Unstable effects.** For some house-and-upgrade pairs, the estimated
  difference falls outside its own bootstrap range. The browser demo labels
  these "unstable"; the API does not flag them yet.
- **Uneven accuracy.** Errors are larger in a few neighborhoods (for example
  Edwards and Meadow Village) and for unusual homes, and the price interval
  does not yet widen for them.
- **Ensemble speed.** The pure-NumPy forests are slow to train (minutes on the
  full grid). The advisor answers in about half a second.

## Project documents and process

| Document | Contents |
| --- | --- |
| [Product contract](docs/PRODUCT_CONTRACT.md) | User, decision, prohibited uses, task-algorithm matrix, evaluation contract |
| [Dataset card](docs/DATASET_CARD.md) | Provenance, checksums, filters, schema, leakage risks, limitations |
| [Model card](docs/MODEL_CARD.md) | The promoted models, their evidence, and their limits |
| [Operations](docs/OPERATIONS.md) | Logs, metrics, rollback |
| [Scope decision](docs/decisions/0001-project-scope.md) | Why this project, and the alternatives rejected |
| [Team ownership](docs/TEAM_OWNERSHIP.md) | Solo project; responsibilities |
| [Template guide](TEMPLATE_GUIDE.md) | The original course template's instructions |

Work proceeded through one issue, branch, and pull request per step. Each PR
records its method, evidence, and test results. Every PR was self-reviewed
(this is a solo project) and merged after CI passed.
