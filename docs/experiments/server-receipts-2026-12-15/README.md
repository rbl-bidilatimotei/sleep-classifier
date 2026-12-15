# Optional server receipt validation

Date: 2026-12-15

The complete explicit synthetic CI selection passes 1,017 tests without failures, errors, or skips.
It includes 80 new server receipt tests. Ruff and whitespace checks pass.
See [verification.json](verification.json) for source hashes and scope.

Observed checks:

- Negotiated active and terminal retries return identical successful reply bytes without extra runner calls
- Legacy requests still reject duplicate sequences
- Exact identity, strict JSON, duplicate headers, request byte caps, and ownership checks precede receipt access
- A single receipt is replaced by the next accepted owned event
- Session and receipt expiry, cancellation, fresh start, failure, close, and reload prevent stale recovery
- Replays do not extend deadlines or consume accepted-event budget
- Allocation and oversized-plan rejection occur before mutation and preserve the preceding receipt
- Unexpected post-mutation serialization failures clear the session and receipt
- Concurrent finish holds the mutation lock, returns busy to competing operations, and publishes before a fresh start can invalidate
- Both original-reply and replayed-reply delivery loss preserve the tested server behavior

The separate synthetic CPU inference check compares the actual runner with direct execution.
It requests every owned reply twice. The runner executes only the original events.
The resulting two prediction records, one skipped epoch, and terminal integrity match direct execution.
Only an isolated random-weight checkpoint is used. No fixed model or final-test observation is loaded.
The production runtime and validated-device guards remain unchanged.

The normal finish plan reserves 833,582 bytes before accepting the event.
This stays below the 1,048,576-byte response limit. The receipt cap is not a total-process memory bound.
The recovery deadline is fixed at original acceptance plus thirty seconds, with active-session idle expiry taking precedence.
Expiry is lazy; no background memory-erasure guarantee is made.

No production client is changed. Test code submits explicit manual retries.
These are synthetic server results, not a live frozen-bundle audit, a real-network fault test, or a durable-delivery claim.
No training, GPU operation, dataset access, external service, or final-test evaluation was performed.
The local JUnit file is `artifacts/server-receipts-2026-12-15/synthetic-tests.xml`.

See the [server guide](../../server-receipts.md) for reproduction and the next client milestone.
