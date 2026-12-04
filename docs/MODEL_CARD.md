# Model card

## Model identity

- **Promoted price model:** student `GradientBoostingRegressor`: 600 trees, learning rate 0.05, depth 3, at least 5 sales per leaf, fit on log price.
- **Premium model** (selected, not yet shown in the product): student `LogisticRegression`, α = 1, on standardized features.
- **Training data:** Ames Housing, `AmesHousing.txt`, SHA-256 `6cfe6cb5…cfcc` (full value in the dataset card). Development sales 2006–2009: 2,095 after filters.
- **Configuration:** `configs/ames.toml`. The candidate grids and the selection record are in `reports/selection.json`.
- **Bundle:** `dsm-project promote` writes `artifacts/advisor/` (`advisor.joblib` plus `metadata.json`). The metadata records the model, the CV evidence, the interval calibration, the data checksum, and the Python version.

## Intended use

- **User:** a homeowner comparing renovation options for their own Ames home.
- **Output:** the estimated sale value before and after one upgrade, the difference with a 90% bootstrap range, a 90% price interval, and the five most similar 2006–2009 sales.
- **Prohibited uses:** pricing a real sale, appraisal, tax assessment, lending or insurance decisions; claims that a renovation will *cause* a value change; use outside Ames or for current prices without retraining.

## Training and selection

- **Preprocessing.**
  - Population filters: normal sales, residential zones, at most 4,000 sq ft.
  - Quality grades encoded 1–5, with 0 for absent.
  - Neighborhood indicators, pooling neighborhoods with under 20 development sales.
  - Log-price target.
- **Leakage controls.** All data-derived rules use development rows only, and estimators standardize inside each training fold.
- **Candidates:** 18 regression and 16 classification configurations across every course family (`configs/ames.toml`). Baselines: the neighborhood-median price, and the base rate.
- **Selection.** Five-fold CV on development rows; lowest mean RMSE, preferring the simplest model within one fold SD of the best. The neural network had the best mean (\$17,077 ± 1,770); gradient boosting (\$17,755 ± 2,510, complexity 4 against 5) was promoted.
- **Uncertainty.**
  - Fold SDs for model choice.
  - Price interval: 5th and 95th percentiles of out-of-fold log residuals (−0.152, +0.149), with 90.0% coverage on held-out development sales.
  - Difference interval: 20 bootstrap refits.
- **Final test:** the 2010 sales (301), opened once on 2026-12-04 by `dsm-project final-test`, after the selection was committed on 2026-11-29. Results are in `reports/final_test.json` and notebook 04.

## Final test (2010, opened once)

| Model | Metric | 2010 value (95% bootstrap interval) | Baseline on 2010 |
| --- | --- | --- | --- |
| Gradient boosting (price) | RMSE / MAE | \$17,572 (15,296–19,853) / \$12,359 (10,996–13,870) | neighborhood median: \$47,186 / \$32,552 |
| Logistic regression (premium) | balanced accuracy / ROC AUC / Brier | 0.866 (0.827–0.903) / 0.942 / 0.099 | base rate: 0.500 / 0.500 / 0.250 |
| Advisor 90% price interval | coverage | 89.4% (5.3% below, 5.3% above) | – |

The 2010 results fall within the cross-validated uncertainty, so there is no sign of selection overfitting. The largest 2010 misses repeat the development pattern: over-predictions of modest older homes, most likely in unrecorded poor condition. Upgrade figures for an individual home differ across reasonable models by a few thousand dollars (notebook 04). The advisor's bootstrap range does not show that between-model spread.

## Evaluation (cross-validated on 2006–2009)

| Model | Metric | Value |
| --- | --- | --- |
| Gradient boosting (price) | RMSE / MAE / RMSE on log price | \$17,755 ± 2,510 / \$12,218 / 0.094 |
| Neighborhood-median baseline | RMSE | \$48,164 |
| Logistic regression (premium) | balanced accuracy / ROC AUC / Brier | 0.858 ± 0.019 / 0.941 / 0.097 |
| Base-rate baseline | balanced accuracy / Brier | 0.500 / 0.250 |

**Price slices** (out-of-fold, notebook 01):
- The cheapest third is over-predicted by about 3%, and the most expensive third under-predicted by about 2%.
- Homes over 60 years old have the largest typical miss (7.1%).
- The worst neighborhoods are Edwards, South & West of ISU, Crawford and Meadow Village (7.4–7.6%).

**Premium:**
- Calibration is close to the diagonal.
- False-premium and false-ordinary errors are balanced (148 and 149).
- Balanced accuracy is 0.75–0.81 in the weakest neighborhoods, which are mostly small.

## Limitations and monitoring

- **Failure modes:**
  - cheap homes in poor, unrecorded condition are predicted too high;
  - unusual homes, such as large homes on large lots (DBSCAN noise, notebook 03), have few comparables;
  - some upgrade effects are unstable: the estimate falls outside its own bootstrap range.
- **Unsupported inputs:** attributes outside the development range are flagged in every response. Unknown neighborhoods use the pooled "Other" group.
- **Drift risk:** the model reflects 2006–2009 prices. Watch the share of out-of-range inputs, and the upgrade mix, at `/metrics`.
- **Delayed outcomes:** accuracy can only be re-measured when new sale prices arrive. Retraining requires rerunning `select` on new development data and opening a new sealed test.
- **Rollback:** serve the previous bundle directory (see [OPERATIONS.md](OPERATIONS.md)).
