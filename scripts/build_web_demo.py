"""Build the self-contained browser demo of the advisor from a promoted bundle.

The page runs the promoted gradient-boosting model and its bootstrap refits in
JavaScript (``web/advisor_engine.js``), so anyone can enter a house and compare
upgrades without running the service. Only fitted parameters and aggregate
statistics are exported: tree splits, leaf values, attribute medians and
ranges, and residual quantiles. No individual sale record is included, so the
comparable-sales tables of the full service are left out.

Usage:
    uv run python scripts/build_web_demo.py --bundle artifacts/advisor
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from dsm_project.data.ames import STRUCTURE_FEATURES
from dsm_project.product import load_advisor, upgrade_catalog

ROOT = Path(__file__).resolve().parent.parent


def _number(value: float) -> float:
    # Ten significant digits keep browser results identical to Python in dollars.
    return float(f"{value:.10g}")


def _tree(tree: Any) -> list[list[float]]:
    nodes: list[list[float]] = []
    for i in range(tree.node_count):
        if tree.feature_[i] < 0:
            nodes.append([_number(tree.value_[i])])
        else:
            nodes.append(
                [
                    int(tree.feature_[i]),
                    _number(tree.threshold_[i]),
                    int(tree.left_[i]),
                    int(tree.right_[i]),
                ]
            )
    return nodes


def _model(model: Any) -> dict[str, Any]:
    if not hasattr(model, "estimators_") or not hasattr(model, "init_"):
        raise ValueError(
            "The web demo supports the student gradient-boosting model only"
        )
    return {
        "init": _number(model.init_),
        "rate": model.learning_rate,
        "trees": [_tree(t) for t in model.estimators_],
    }


def export_payload(bundle: str | Path) -> dict[str, Any]:
    """Return the JSON-serializable model and settings for the browser engine."""

    advisor, metadata = load_advisor(bundle)
    return {
        "model_name": metadata["model_name"],
        "dataset": metadata["dataset"]["name"],
        "features": list(advisor.feature_columns),
        "structure": list(STRUCTURE_FEATURES),
        "neighborhoods": list(advisor.neighborhood_names_),
        "defaults": advisor.defaults_,
        "ranges": {k: list(v) for k, v in advisor.ranges_.items()},
        "quantiles": list(advisor.residual_quantiles_),
        "level": advisor.interval_level,
        "area_per_car": advisor.context_["area_per_car"],
        "upgrades": {k: u.label for k, u in upgrade_catalog().items()},
        "main": _model(advisor.model_),
        "bootstrap": [_model(m) for m in advisor.bootstrap_models_],
    }


def build_page(bundle: str | Path) -> str:
    """Return the complete demo page for a promoted bundle."""

    template = (ROOT / "web" / "advisor_template.html").read_text(encoding="utf-8")
    engine = (ROOT / "web" / "advisor_engine.js").read_text(encoding="utf-8")
    payload = json.dumps(export_payload(bundle), separators=(",", ":"))
    page = template.replace("__ENGINE__", engine).replace("__MODEL__", payload)
    # The template is a page body; give the standalone file its document head.
    head = (
        '<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<style>body{margin:0}</style>\n"
    )
    return head + page + "\n</html>\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", default="artifacts/advisor")
    parser.add_argument("--output", default="docs/demo/index.html")
    arguments = parser.parse_args()
    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_page(arguments.bundle), encoding="utf-8")
    print(f"Wrote {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
