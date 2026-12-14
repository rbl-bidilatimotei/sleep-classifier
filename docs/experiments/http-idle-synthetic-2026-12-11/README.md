# Idle-expiry audit: synthetic validation

Execution and review date: 2026-12-11.
The economical synthetic test selection passes 714 tests. Ruff and whitespace checks pass.

## Observed in-process API checks

The complete audit passes against the actual API routes with a random-weight version-1.1 CPU fixture and shared virtual clock.
Seven requests cover readiness, initial start, wrong-owner rejection, post-idle readiness, expired-owner rejection, and recovery start/finish.
The default virtual waits are one second and two and a half seconds. The tests do not sleep in real time.
The timing window is valid, six cases pass, and the fresh session reports fixed-state integrity.
The audit submits no sensor observations and requests no prediction epochs.

A deliberately broken test service refreshes activity after rejected submissions.
That control retains the old owner at the observation time. The audit rejects its unexpected successful old-owner finish.
It stops after five requests and preserves failure evidence. It does not retry or clean up automatically.
This negative control tests whether the audit can detect the intended policy violation.

After synthetic server startup, the tests forbid observer checkpoint restoration, runtime validation, and GPU availability queries.
They still exercise the actual HTTP routes and intended timing logic.
This is a synthetic API check, not a live operator run against the retained Docker image.
The default operator output remains fresh; notebook 54 prepares that manual run.

## Bounds and failure coverage

Tests cover slow replies, missed timing windows, incomplete waits, invalid or backward clocks, timeout failures, and bad protocol replies.
Existing foreign owners remain untouched after an unsuccessful audit start.
Selected service bytes are pinned before and after the audit. Bundle or configuration drift fails publication status.
Timing/source postcheck failures retain previously successful HTTP case evidence without inventing a failed response.
No automatic retry, cancellation, or cleanup request is sent on failure.

Recording-shell tests run the actual notebook gate with alternate settings, disabled execution, and existing output.
The default dedicated profile uses port 8001 and three seconds. The ordinary service stays at ten minutes.
Notebook 54 passes fresh-kernel report-only execution with requests and waits skipped.
The source notebook is output-free and leaves setup and live requests disabled.

## Scope

No live external service request, frozen-model replay, training, GPU use, or final-test observation read occurred.
The synthetic server restores random CPU fixture weights, with no prediction epochs requested by this audit.
The local configuration is declared evidence. It does not independently attest the remote server's actual timeout.
The result observes old-owner rejection after idleness and fresh-session recovery.
It cannot independently identify which operation performed lazy cleanup.
The production model, API, feature pipeline, runtime guard, and normal service profile remain unchanged.
