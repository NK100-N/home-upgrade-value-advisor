"""Build, save, and load the promoted advisor bundle.

A bundle is one directory holding ``advisor.joblib`` and ``metadata.json``.
The metadata records the selected model, its cross-validated evidence, the
data source and checksum, the interval calibration, and the package versions,
so a running service can always say exactly what it is serving.
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset
from dsm_project.data.ames import STRUCTURE_FEATURES
from dsm_project.data.splits import time_partition
from dsm_project.evaluation.cross_validation import (
    cross_validate_with_predictions,
    summarize,
)
from dsm_project.experiments.selection import Candidate
from dsm_project.product.advisor import UpgradeAdvisor, upgrade_catalog

BUNDLE_SCHEMA = 1


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_advisor(
    dataset: ProjectDataset,
    config: ProjectConfig,
    candidate: Candidate,
    *,
    bootstrap: int = 20,
) -> tuple[UpgradeAdvisor, dict[str, Any]]:
    """Fit the advisor on development rows and return it with its evidence."""

    if candidate.task != "regression" or not candidate.log_target:
        raise ValueError("The advisor needs a log-target regression candidate")
    folds, held_out = cross_validate_with_predictions(
        dataset,
        config,
        task_name="regression",
        fit_predict=candidate.fit_predict(dataset),
    )
    development = time_partition(dataset.observations, config).development
    development = development.reset_index(drop=True)
    residuals = np.log(development["sale_price"].to_numpy(float)) - np.log(held_out)
    task = dataset.tasks["regression"]
    neighborhood_columns = tuple(
        c for c in task.feature_columns if c.startswith("nbhd_")
    )
    advisor = UpgradeAdvisor(
        make_model=candidate.build,
        model_label=candidate.label,
        neighborhood_columns=neighborhood_columns,
        bootstrap=bootstrap,
    ).fit(development, residuals)
    low, high = advisor.residual_quantiles_
    covered = float(np.mean((residuals >= low) & (residuals <= high)))
    evidence = {
        "cross_validation": summarize(folds),
        "interval_level": advisor.interval_level,
        "interval_log_quantiles": [low, high],
        "held_out_coverage": covered,
    }
    return advisor, evidence


def save_advisor(
    advisor: UpgradeAdvisor,
    evidence: dict[str, Any],
    dataset: ProjectDataset,
    config: ProjectConfig,
    directory: str | Path,
) -> Path:
    """Persist the advisor and its metadata into one directory."""

    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(advisor, output / "advisor.joblib")
    data_path = config.root / str(config.dataset.get("path", ""))
    metadata = {
        "schema_version": BUNDLE_SCHEMA,
        "created_at": datetime.now(tz=UTC).isoformat(),
        "model_name": advisor.model_label,
        "task_name": "regression",
        "feature_names": list(advisor.feature_columns),
        "structure_features": list(STRUCTURE_FEATURES),
        "neighborhoods": list(advisor.neighborhood_names_),
        "upgrades": {key: u.label for key, u in upgrade_catalog().items()},
        "training_rows": int(len(advisor.comparable_rows_)),
        "bootstrap_refits": advisor.bootstrap,
        "evidence": evidence,
        "dataset": {
            "name": dataset.provenance.name,
            "source": dataset.provenance.source,
            "license": dataset.provenance.license,
            "path": str(config.dataset.get("path", "")),
            "sha256": file_sha256(data_path) if data_path.is_file() else None,
        },
        "configuration": str(config.path),
        "python_version": platform.python_version(),
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return output


def load_advisor(directory: str | Path) -> tuple[UpgradeAdvisor, dict[str, Any]]:
    """Load a bundle and check that its metadata matches the advisor."""

    source = Path(directory)
    model_path, metadata_path = source / "advisor.joblib", source / "metadata.json"
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Incomplete advisor bundle: {source}")
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("schema_version") != BUNDLE_SCHEMA:
        raise ValueError("Unsupported advisor bundle schema")
    advisor = joblib.load(model_path)
    if list(advisor.feature_columns) != metadata["feature_names"]:
        raise ValueError("Advisor features do not match the bundle metadata")
    return advisor, metadata
