"""The Home Upgrade Value Advisor: before/after estimates for one house.

What the advisor computes
-------------------------
For a described house x and a proposed upgrade u, let x' = u(x) be the same
house with the upgraded attributes changed and every other attribute held
fixed. With the promoted price model f, fitted on log price:

* **Before and after values.** exp f(x) and exp f(x').
* **Price intervals.** Out-of-fold log residuals r_i = log y_i - f_{-k(i)}(x_i)
  come from cross-validation on development rows, so each one is the error on
  a home the fitted model had not seen. The interval
  [exp(f(x) + q_lo), exp(f(x) + q_hi)] uses the empirical quantiles q of those
  residuals: a split-conformal style interval with nominal coverage
  ``interval_level``.
* **Difference interval.** The residual of one house is shared by its before
  and after estimates, so it largely cancels in the difference. The
  uncertainty that remains is about the fitted *effect*, which is estimated by
  refitting the model on B bootstrap resamples of the development rows and
  taking percentiles of the B differences.
* **Comparable homes.** The k nearest development sales to x and to x' in
  standardized physical-attribute space (student kNN).
* **Range flags.** Any attribute outside the development range is reported,
  because the model is extrapolating there.

The difference is an *association* learned from observed sales, not a causal
effect of renovating. Every response carries that statement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from dsm_project.algorithms.student.neighbors import KNeighborsRegressor
from dsm_project.data.ames import POOLED_NEIGHBORHOOD, QUALITY_SCALE, STRUCTURE_FEATURES

QUALITY_NAMES = {code: name for name, code in QUALITY_SCALE.items()} | {0: "None"}

DISCLAIMER = (
    "Estimates describe associations in Ames, Iowa sales from 2006 to 2009. "
    "They are not an appraisal, and they do not show that this renovation would "
    "cause this change in value."
)


@dataclass(frozen=True)
class Upgrade:
    """A named change to one or more house attributes."""

    key: str
    label: str
    description: str

    def apply(
        self, house: dict[str, float], context: dict[str, float]
    ) -> dict[str, float]:
        changed = dict(house)
        if self.key.startswith("quality:"):
            column, level = self.key.split(":")[1:]
            if house[column] <= 0 and column == "bsmt_qual":
                raise ValueError("This house has no basement to upgrade")
            changed[column] = max(house[column], float(level))
        elif self.key == "add_full_bath":
            changed["full_bath"] = house["full_bath"] + 1
        elif self.key == "add_half_bath":
            changed["half_bath"] = house["half_bath"] + 1
        elif self.key == "central_air":
            changed["central_air"] = 1.0
        elif self.key == "add_fireplace":
            changed["fireplaces"] = house["fireplaces"] + 1
            changed["fireplace_qu"] = max(house["fireplace_qu"], 3.0)
        elif self.key == "add_garage_bay":
            changed["garage_cars"] = house["garage_cars"] + 1
            changed["garage_area"] = house["garage_area"] + context["area_per_car"]
        elif self.key == "add_deck":
            changed["wood_deck_sf"] = house["wood_deck_sf"] + 200.0
        else:
            raise ValueError(f"Unknown upgrade {self.key!r}")
        return changed


def upgrade_catalog() -> dict[str, Upgrade]:
    """Return every supported upgrade keyed by its stable identifier."""

    upgrades = []
    for column, label in (
        ("kitchen_qual", "Kitchen"),
        ("exter_qual", "Exterior"),
        ("bsmt_qual", "Basement"),
        ("heating_qc", "Heating"),
    ):
        for level in (4, 5):
            name = "Good" if level == 4 else "Excellent"
            upgrades.append(
                Upgrade(
                    f"quality:{column}:{level}",
                    f"{label} quality to {name}",
                    f"Raise {label.lower()} quality to {name} if it is lower.",
                )
            )
    upgrades += [
        Upgrade(
            "add_full_bath", "Add a full bathroom", "One more above-grade full bath."
        ),
        Upgrade(
            "add_half_bath", "Add a half bathroom", "One more above-grade half bath."
        ),
        Upgrade("central_air", "Install central air", "Central air conditioning."),
        Upgrade(
            "add_fireplace",
            "Add a fireplace",
            "One more fireplace, at least Typical quality.",
        ),
        Upgrade(
            "add_garage_bay",
            "Add a garage bay",
            "One more car of garage capacity with the typical area per car.",
        ),
        Upgrade(
            "add_deck", "Add a 200 sq ft deck", "200 more square feet of wood deck."
        ),
    ]
    return {upgrade.key: upgrade for upgrade in upgrades}


class UpgradeAdvisor:
    """Price model, bootstrap refits, residual quantiles, and comparables."""

    def __init__(
        self,
        *,
        make_model: Any,
        model_label: str,
        neighborhood_columns: tuple[str, ...],
        interval_level: float = 0.9,
        bootstrap: int = 20,
        comparables: int = 5,
        random_state: int = 438,
    ) -> None:
        if not 0.5 <= interval_level < 1.0:
            raise ValueError("interval_level must lie in [0.5, 1)")
        if bootstrap < 2:
            raise ValueError("bootstrap must be at least 2")
        self.make_model = make_model
        self.model_label = model_label
        self.neighborhood_columns = tuple(neighborhood_columns)
        self.interval_level = float(interval_level)
        self.bootstrap = int(bootstrap)
        self.comparables = int(comparables)
        self.random_state = int(random_state)

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return (*STRUCTURE_FEATURES, *self.neighborhood_columns)

    def fit(
        self, development: pd.DataFrame, held_out_log_residuals: np.ndarray
    ) -> UpgradeAdvisor:
        """Fit on development rows; residuals must be out-of-fold log errors."""

        residuals = np.asarray(held_out_log_residuals, dtype=float)
        if residuals.shape != (len(development),) or not np.isfinite(residuals).all():
            raise ValueError("Need one finite held-out residual per development row")
        x = development[list(self.feature_columns)].to_numpy(dtype=float)
        log_price = np.log(development["sale_price"].to_numpy(dtype=float))
        self.model_ = self.make_model().fit(x, log_price)
        rng = np.random.default_rng(self.random_state)
        self.bootstrap_models_ = []
        for _ in range(self.bootstrap):
            rows = rng.integers(0, len(x), size=len(x))
            self.bootstrap_models_.append(
                self.make_model().fit(x[rows], log_price[rows])
            )
        tail = (1.0 - self.interval_level) / 2.0
        self.residual_quantiles_ = (
            float(np.quantile(residuals, tail)),
            float(np.quantile(residuals, 1.0 - tail)),
        )
        structure = development[list(STRUCTURE_FEATURES)].to_numpy(dtype=float)
        self.neighbors_ = KNeighborsRegressor(n_neighbors=self.comparables).fit(
            structure, development["sale_price"].to_numpy(dtype=float)
        )
        shown = [
            "yr_sold",
            "neighborhood",
            "sale_price",
            "gr_liv_area",
            "year_built",
            "overall_qual",
            "kitchen_qual",
            "full_bath",
            "garage_cars",
        ]
        self.comparable_rows_ = development[shown].reset_index(drop=True)
        self.ranges_ = {
            column: (float(development[column].min()), float(development[column].max()))
            for column in STRUCTURE_FEATURES
        }
        self.defaults_ = {
            column: float(development[column].median()) for column in STRUCTURE_FEATURES
        }
        cars = development["garage_cars"] > 0
        self.context_ = {
            "area_per_car": float(
                (
                    development.loc[cars, "garage_area"]
                    / development.loc[cars, "garage_cars"]
                ).median()
            )
        }
        self.neighborhoods_ = tuple(
            column.removeprefix("nbhd_") for column in self.neighborhood_columns
        )
        self.neighborhood_names_ = tuple(
            sorted(set(development["neighborhood_group"]) - {POOLED_NEIGHBORHOOD})
        ) + (POOLED_NEIGHBORHOOD,)
        return self

    def _row(self, house: dict[str, float], neighborhood: str) -> np.ndarray:
        missing = set(STRUCTURE_FEATURES) - set(house)
        if missing:
            raise ValueError(f"Missing house attributes: {sorted(missing)}")
        if neighborhood not in self.neighborhood_names_:
            neighborhood = POOLED_NEIGHBORHOOD
        indicators = [
            1.0 if column == f"nbhd_{neighborhood.lower()}" else 0.0
            for column in self.neighborhood_columns
        ]
        values = [float(house[column]) for column in STRUCTURE_FEATURES]
        if not np.isfinite(values).all():
            raise ValueError("House attributes must be finite numbers")
        return np.array([[*values, *indicators]])

    def _comparables(self, house: dict[str, float]) -> list[dict[str, Any]]:
        structure = np.array([[float(house[c]) for c in STRUCTURE_FEATURES]])
        distances, indices = self.neighbors_.kneighbors(structure)
        rows = self.comparable_rows_.iloc[indices[0]].copy()
        rows["kitchen_qual"] = rows["kitchen_qual"].map(QUALITY_NAMES)
        rows["distance"] = distances[0].round(3)
        return rows.to_dict(orient="records")

    def out_of_range(self, house: dict[str, float]) -> list[str]:
        """Return the attributes outside the development range."""

        return [
            column
            for column, (low, high) in self.ranges_.items()
            if not low <= float(house[column]) <= high
        ]

    def advise(
        self, house: dict[str, float], neighborhood: str, upgrade_key: str
    ) -> dict[str, Any]:
        """Return before/after values, intervals, comparables, and flags."""

        catalog = upgrade_catalog()
        if upgrade_key not in catalog:
            raise ValueError(f"Unknown upgrade {upgrade_key!r}")
        upgrade = catalog[upgrade_key]
        upgraded = upgrade.apply(house, self.context_)
        before_row, after_row = (
            self._row(house, neighborhood),
            self._row(upgraded, neighborhood),
        )
        before_log = float(self.model_.predict(before_row)[0])
        after_log = float(self.model_.predict(after_row)[0])
        differences = np.array(
            [
                np.exp(m.predict(after_row)[0]) - np.exp(m.predict(before_row)[0])
                for m in self.bootstrap_models_
            ]
        )
        tail = 100 * (1.0 - self.interval_level) / 2.0
        low, high = self.residual_quantiles_

        def value(log_value: float) -> dict[str, float]:
            return {
                "estimate": round(float(np.exp(log_value)), 0),
                "low": round(float(np.exp(log_value + low)), 0),
                "high": round(float(np.exp(log_value + high)), 0),
            }

        changed = {
            column: {"from": house[column], "to": upgraded[column]}
            for column in STRUCTURE_FEATURES
            if upgraded[column] != house[column]
        }
        return {
            "upgrade": {"key": upgrade.key, "label": upgrade.label, "changes": changed},
            "neighborhood_used": neighborhood
            if neighborhood in self.neighborhood_names_
            else POOLED_NEIGHBORHOOD,
            "before": value(before_log),
            "after": value(after_log),
            "difference": {
                "estimate": round(float(np.exp(after_log) - np.exp(before_log)), 0),
                "low": round(float(np.percentile(differences, tail)), 0),
                "high": round(float(np.percentile(differences, 100 - tail)), 0),
            },
            "interval_level": self.interval_level,
            "comparables_before": self._comparables(house),
            "comparables_after": self._comparables(upgraded),
            "out_of_range": sorted(
                set(self.out_of_range(house)) | set(self.out_of_range(upgraded))
            ),
            "no_change": not changed,
            "model": self.model_label,
            "disclaimer": DISCLAIMER,
        }
