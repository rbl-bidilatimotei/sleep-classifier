# HTTP lifecycle audit: synthetic validation

Execution and review date: 2026-12-09.
The economical synthetic test selection passes 555 tests. Ruff and whitespace checks pass.

## Observed in-process API result

The complete audit passes against the actual FastAPI routes with a random-weight version-1.1 CPU fixture.
It makes twelve requests: readiness and eleven fixed probes.
Competing starts, wrong owners, and future or stale sequences return the exact expected error bodies.
Correct owner cancellation succeeds at sequence one. The former owner is then rejected.
A fresh zero-duration recovery session starts and finishes with zero emitted epochs and clean reported integrity.
The service releases its session. The client report contains no ownership tokens.

After synthetic server startup, the test forbids observer checkpoint restoration, runtime validation, and GPU availability queries.
The client still completes the audit. No sensor events or prediction epochs are requested.
This is an in-process synthetic API check, not an operator run against the retained frozen-model Docker service.
The default operator output directory remains fresh. Notebook 52 prepares that manual test.

## Failure and transport coverage

Synthetic probes cover abrupt timeouts, malformed and oversized replies, wrong identities, and changed expected bundle files.
Failures stop immediately and retain sanitized partial evidence without retries or exception cleanup requests.
A failed initial start does not cancel an existing foreign session.
A post-audit bundle-integrity failure preserves the successful request-case evidence while failing the overall audit.
Exclusive publication and protected destination checks preserve existing evidence and bundle files.

Shared bounded JSON decoding preserves the original replay client's status policies and safe error codes.
Tests cover malformed JSON, nonfinite values, media types, compression, redirects, byte bounds, and transport failures.
Recording-shell tests run notebook 52's actual gate with an alternate config, disabled execution, and an existing destination.
The source notebook is output-free and leaves setup and live requests disabled.
Fresh-kernel HTML generation passes with all operation cells skipped.

## Scope

No live external service request, frozen-model replay, training, GPU use, or final-test observation read occurred.
The synthetic CPU server restores random test weights. It requests no prediction epochs.
The report checks sequential API behavior and advertised identity, not independent remote model or runtime attestation.
Cancellation is not a completed session. Only the fresh recovery session supplies terminal integrity claims.
Idle expiry, parallel races, and durable lost-response recovery remain outside this audit.
