# Operations

The advisor is a single FastAPI process (`dsm-project serve-advisor`) serving
one immutable bundle directory. It is a course demonstration, not a production
deployment, so the objectives below are modest and stated so that they can be
checked.

## Service objectives

- **Latency:** p50 under 1 s per advice request on a laptop. The measured p50 is about 450 ms (21 boosting models × 2 rows).
- **Correctness:** every response names the model that produced it (`model` field, `/health`, `/model`).
- **Model quality:** cross-validated RMSE about \$17.8k, and the final-test result in `reports/final_test.json`. A retrained model is promoted only if it beats the neighborhood-median baseline (product contract).

## Logs and metrics

- **Logs:** one JSON line per request (`dsm_project.monitoring.logging`), with the request id, model name, row count, and level. **House descriptions are never logged**, and a test asserts this (`tests/test_advisor.py`).
- **Metrics:** `GET /metrics` reports request and error counts, latency p50 and p95 over the last 1,000 requests, counts of out-of-range attributes, and counts per upgrade.

## Alerts and diagnosis

| Signal | Threshold | First check | Likely causes |
| --- | --- | --- | --- |
| Error share (`errors / requests`) | above 10% | recent 422 details in the logs | client sending unknown attributes; schema change |
| Latency p95 | above 2 s | `/metrics` latency, host load | larger bundle (more trees or refits); slow host |
| Out-of-range counts | one attribute dominating | `/metrics` out_of_range_counts | users with homes unlike the 2006–2009 data; input-unit mistakes (for example square meters) |

## Deployment and rollback

- **Build:** `dsm-project --config configs/ames.toml promote --output artifacts/advisor-YYYYMMDD`. The bundle's `metadata.json` records the model, evidence, data checksum, and configuration.
- **Deploy:** `dsm-project serve-advisor --artifact artifacts/advisor-YYYYMMDD`. In Docker, mount the bundle over `/app/artifacts/advisor` (see `compose.yaml`).
- **Health check:** `GET /health` returns the model name.
- **Rollback:** restart the service with the previous bundle directory. Bundles are never edited in place, so the previous one is unchanged. `load_advisor` rejects a bundle whose metadata does not match its model.

## Incident record

**2026-11-29: advisor latency about 0.9 s per request.**
- **Observed:** p50 of 903 ms in `/metrics` during the first real-bundle check.
- **Hypotheses:** (a) the kNN comparables search over 2,095 rows; (b) scoring 21 boosting models separately for the before and after rows.
- **Evidence:** the latency scaled with the number of bootstrap models, not with the kNN size.
- **Mitigation:** score both rows in one call per model.
- **Verification:** p50 fell to 450 ms with identical outputs (`tests/test_advisor.py`; PR #30).
- **Follow-up:** the browser demo runs the same models in JavaScript in a few milliseconds per upgrade.
