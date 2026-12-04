"""FastAPI service for the Home Upgrade Value Advisor.

Endpoints
---------
GET  /            the web form
GET  /health      liveness plus the served model identity
GET  /model       bundle metadata (model, evidence, data checksum)
GET  /schema      attributes with defaults and ranges, neighborhoods, upgrades
POST /advise      before/after values, intervals, comparables, and flags
GET  /metrics     request, error, and latency counters, plus range-flag counts

Request logs record a request id, the upgrade, latency, and the number of
out-of-range attributes. They never record the house description.
"""

from __future__ import annotations

import logging
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from dsm_project.product import load_advisor, upgrade_catalog

LOGGER = logging.getLogger("dsm_project.advisor")


class AdviceRequest(BaseModel):
    """One house, its neighborhood, and one proposed upgrade."""

    model_config = ConfigDict(extra="forbid")

    # Omitted attributes take the typical (median) development value.
    house: dict[str, float] = Field(default_factory=dict, max_length=64)
    neighborhood: str = Field(min_length=1, max_length=40)
    upgrade: str = Field(min_length=1, max_length=40)


class ServiceMetrics:
    """In-process counters exposed at /metrics."""

    def __init__(self, window: int = 1_000) -> None:
        self.requests = 0
        self.errors = 0
        self.latencies: deque[float] = deque(maxlen=window)
        self.out_of_range: Counter[str] = Counter()
        self.upgrades: Counter[str] = Counter()

    def snapshot(self) -> dict[str, Any]:
        latencies = np.array(self.latencies) if self.latencies else np.zeros(1)
        return {
            "requests": self.requests,
            "errors": self.errors,
            "latency_ms_p50": round(float(np.percentile(latencies, 50)), 2),
            "latency_ms_p95": round(float(np.percentile(latencies, 95)), 2),
            "out_of_range_counts": dict(self.out_of_range),
            "upgrade_counts": dict(self.upgrades),
        }


def create_advisor_app(artifact_directory: str | Path) -> FastAPI:
    """Create a service whose behavior is fixed by one advisor bundle."""

    advisor, metadata = load_advisor(artifact_directory)
    metrics = ServiceMetrics()
    app = FastAPI(title="Home Upgrade Value Advisor", version="1.0.0")
    page = (Path(__file__).parent / "static" / "advisor.html").read_text(
        encoding="utf-8"
    )

    @app.get("/", response_class=HTMLResponse)
    def form() -> str:
        return page

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": str(metadata["model_name"])}

    @app.get("/model")
    def model() -> dict[str, Any]:
        return dict(metadata)

    @app.get("/schema")
    def schema() -> dict[str, Any]:
        return {
            "attributes": {
                column: {"default": advisor.defaults_[column], "min": low, "max": high}
                for column, (low, high) in advisor.ranges_.items()
            },
            "neighborhoods": list(advisor.neighborhood_names_),
            "upgrades": {key: u.label for key, u in upgrade_catalog().items()},
            "dataset": metadata["dataset"]["name"],
        }

    @app.get("/metrics")
    def service_metrics() -> dict[str, Any]:
        return metrics.snapshot()

    @app.post("/advise")
    def advise(request: AdviceRequest) -> dict[str, Any]:
        request_id = str(uuid4())
        started = time.perf_counter()
        metrics.requests += 1
        unknown = set(request.house) - set(advisor.defaults_)
        try:
            if unknown:
                raise ValueError(f"Unknown house attributes: {sorted(unknown)}")
            house = {**advisor.defaults_, **request.house}
            result = advisor.advise(house, request.neighborhood, request.upgrade)
        except ValueError as error:
            metrics.errors += 1
            LOGGER.warning("advice rejected", extra={"request_id": request_id})
            raise HTTPException(status_code=422, detail=str(error)) from error
        latency = 1_000 * (time.perf_counter() - started)
        metrics.latencies.append(latency)
        metrics.upgrades[request.upgrade] += 1
        metrics.out_of_range.update(result["out_of_range"])
        LOGGER.info(
            "advice completed",
            extra={
                "request_id": request_id,
                "model_name": metadata["model_name"],
                "row_count": 1,
            },
        )
        return {"request_id": request_id, "latency_ms": round(latency, 2), **result}

    return app
