# Decisive idle-response window: regression and synthetic validation

Execution and review date: 2026-12-11.
The economical synthetic selection passes 794 tests. Ruff and whitespace checks pass.

## Reproduced defect

Before the fix, this command fails with two `DID NOT RAISE HTTPReplayError` results:

```bash
uv run --locked --no-sync python -m pytest -q   tests/test_http_idle_response_window.py::test_late_old_owner_response_is_inconclusive
```

A one-second delay affects only the fifth old-owner request. Readiness still returns inside the original window.
Both correct and deliberately refreshed services return expiry after both possible deadlines. The old observer incorrectly passes both.
This isolates the missing final-response bound. No server instrumentation or live requests are needed to reproduce it.

## Corrected behavior

The observer records the decisive request start and validated response end.
Both must precede the earliest possible refreshed deadline. Equality and lateness are inconclusive failures.
A request that cannot start in time is not sent. A late response stops before recovery requests.
Successful HTTP cases remain recorded when a later timing check fails.
A timely correct service still passes all six cases in seven requests. The timing report uses schema version 1.1.0.
Readiness and decisive-response flags are separate; the combined flag requires both.

Synthetic tests check exact cutoff equality, just-before and just-after responses, and a client-side pause before transmission.
Actual in-process CPU routes reject delayed arrival and delayed replies under both correct and injected refresh behavior.
The tests use a shared virtual clock and do not sleep in real time.
New server fixtures restore random CPU test weights but request no prediction epochs.

The pure saved-window consumer rejects legacy reports, missing fields, invalid numbers, inconsistent chronology, and widened cutoffs.
Derived-value tolerance cannot widen the final strict bound. Sleep totals cannot exceed observed elapsed time.
Notebook tests execute the actual gate, reject a stale kernel, and refuse legacy cached timing without changing its bytes.

## Operator rerun and scope

The version-1.1 operator audit is unrun. Its fresh destination is `artifacts/http-idle-response-window/run-01`.
The original version-1.0 report remains untouched and cannot be upgraded by inferring absent timestamps.
Notebooks 54 and 55 pass fresh-kernel report-only execution with live operations skipped.
Notebook 54 identifies its cached timing as legacy; notebook 55 requires the new version.

No live external requests, frozen-model replay, training, GPU use, or final-test observation reads occurred.
The model, server endpoints, retained runtime, feature pipeline, and normal service profile remain unchanged.
The result remains conditional on declared server timing and configuration. It is not independent remote attestation.
