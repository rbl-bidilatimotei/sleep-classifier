# Decisive idle-response window

Notebook 54 observed expiry and recovery, but its version-1.0 timing flag covers only readiness.
The old-owner check can arrive after a hypothetical refreshed deadline. Even an incorrect refresh policy then returns expiry.
A deterministic one-second delay on that fifth request reproduces the false pass.

This change bounds the decisive exchange and emits audit-report schema version 1.1.0.
It changes the observer, not the server API, model, feature pipeline, bundle schema, or normal service settings.

## What must be timed

| Observation | Required bound |
| --- | --- |
| Wrong-owner response | Before the original declared idle deadline |
| Readiness request | At or after the original declared idle deadline |
| Readiness response | Before the earliest possible refreshed deadline |
| Old-owner request start | Before that same refreshed deadline |
| Validated old-owner response end | Strictly before that same refreshed deadline |

The earliest possible refreshed deadline equals wrong-owner request start plus the declared timeout.
The actual remote refresh could occur later. Requiring rejection before the earliest possible deadline is conservative.
Equality is inconclusive and must fail. A deadline tolerance does not widen the final response bound.
If the request cannot start in time, no fifth request is sent. If its response arrives late, no recovery requests follow.
A timing failure preserves earlier successful HTTP case evidence without inventing a failed response.

## Run the follow-up

1. Restart the notebook kernel before using the updated observer.
2. Start the same [dedicated CPU service](http-idle-expiry-audit.md#start-the-dedicated-cpu-service) on port 8001.
3. Keep `service-cpu-idle-audit.yaml` at the declared three-second timeout.
4. Check `configs/http-idle-response-window.yaml`.
5. Run the new command with its fresh output directory.

```bash
uv run --locked --no-sync --group service --extra cpu python -u \
  -m sleep_classifier.http_idle_expiry_audit --config configs/http-idle-response-window.yaml --run
```

Alternatively, enable `RUN_AUDIT` in notebook 55. Setup and live requests remain disabled by default.
The observer requires at most seven requests and two bounded waits. No sensor events or prediction epochs are requested.
No training, GPU use, new model export, or final-test observation access is required.
The retained matching CPU image stays `sleep-classifier:cpu-754533ad9492`.

## Evidence fields

The new report records old-owner request start and validated response end as relative monotonic offsets.
`readiness_window_valid` describes the readiness observation.
`expiry_response_window_valid` describes the decisive old-owner exchange.
`timing_window_valid` is true only after both checks succeed. A passed overall audit still requires recovery and source-integrity checks.
`REPORT_SCHEMA_VERSION` lets notebook 55 reject a stale kernel before starting live requests.

The pure `IdleResponseWindowEvidence.verify(report)` consumer checks saved timing consistency without I/O or model operations.
It rejects version-1.0 evidence, missing timestamps, nonfinite values, invalid chronology, false flags, and equality or lateness at the cutoff.
It is not a full identity, provenance, or HTTP-transcript verifier.
Notebook 55 separately checks expected local bundle and service-file hashes before interpreting a saved timing pass.

## Preserve the original result

The original report remains in `artifacts/http-idle-expiry-audit/run-01`.
Its six successful protocol cases and readiness timing remain useful observations.
Its missing final-response timestamps cannot be reconstructed. Do not edit the report or relabel its schema.
The new output is `artifacts/http-idle-response-window/run-01`. Use a fresh path for another intentional attempt.
Notebook 54 now labels cached version-1.0 timing as legacy. It does not silently reinterpret that report.

Unexpected failures never cause automatic retries, cancellation, or cleanup requests.
A correct but slow service can fail the timing window; this is inconclusive evidence, not proof of a server defect.
The result remains conditional on the declared configuration. Remote timeout and exact lazy-cleanup operation are not independently attested.
The model, final test, original report, and existing acceptance page remain unchanged.
