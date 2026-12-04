"""Check that the browser engine reproduces the Python advisor exactly.

Runs ``web/advisor_engine.js`` in V8 on the exported model and compares every
upgrade for the median house and 25 random houses (including an unknown
neighborhood and houses without a basement) with ``UpgradeAdvisor.advise``.

Usage (mini-racer is a verification-only tool, not a project dependency):
    uv run --with mini-racer python scripts/verify_web_demo.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from py_mini_racer import MiniRacer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_web_demo import ROOT, export_payload  # noqa: E402

from dsm_project.product import load_advisor, upgrade_catalog  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", default="artifacts/advisor")
    arguments = parser.parse_args()
    advisor, _ = load_advisor(arguments.bundle)
    context = MiniRacer()
    context.eval((ROOT / "web" / "advisor_engine.js").read_text(encoding="utf-8"))
    context.eval(f"var M = {json.dumps(export_payload(arguments.bundle))};")

    rng = np.random.default_rng(0)
    houses = [(dict(advisor.defaults_), "NAmes")]
    for _ in range(25):
        house = dict(advisor.defaults_)
        for column in ("overall_qual", "kitchen_qual", "exter_qual", "heating_qc"):
            house[column] = float(rng.integers(1, 6))
        house["garage_cars"] = float(rng.integers(0, 4))
        house["full_bath"] = float(rng.integers(1, 4))
        house["gr_liv_area"] = float(rng.integers(700, 3000))
        house["year_built"] = float(rng.integers(1900, 2009))
        house["bsmt_qual"] = float(rng.integers(0, 6))
        names = (*advisor.neighborhood_names_, "Nowhere")
        houses.append((house, str(names[rng.integers(len(names))])))

    worst, compared = 0.0, 0
    for house, neighborhood in houses:
        for key in upgrade_catalog():
            arguments_js = ",".join(json.dumps(v) for v in (house, neighborhood, key))
            call = f"advise(M,{arguments_js})"
            try:
                expected = advisor.advise(house, neighborhood, key)
            except ValueError:
                message = context.eval(
                    f"(()=>{{try{{{call};return ''}}catch(e){{return e.message}}}})()"
                )
                assert "basement" in message, message
                continue
            actual = json.loads(context.eval(f"JSON.stringify({call})"))
            for part in ("before", "after", "difference"):
                for field in ("estimate", "low", "high"):
                    worst = max(worst, abs(expected[part][field] - actual[part][field]))
            assert sorted(expected["out_of_range"]) == actual["out_of_range"]
            assert expected["no_change"] == actual["no_change"]
            compared += 1
    print(f"Compared {compared} house-upgrade pairs; largest difference ${worst:.0f}.")
    if worst > 1:
        raise SystemExit("The browser engine disagrees with the Python advisor.")


if __name__ == "__main__":
    main()
