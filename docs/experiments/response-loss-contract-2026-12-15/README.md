# Response-loss fault controls

Date: 2026-12-15

The 22 focused fault tests pass. The complete explicit CI allowlist passes 937 tests without failures, errors, or skips.
Ruff and whitespace checks pass. See [verification.json](verification.json) for source hashes and scope.

The tests connect the actual HTTP routes, session service, and bounded client decoder through an in-memory relay.
A recording fake replaces model execution. The fixture forbids network transport, model loading, and runtime verification.
The healthy-delivery control confirms that the relay reaches the real session implementation.
Post-acceptance fault injection requires an actual successful HTTP response before discarding it.
A second control rejects an attempt to apply that fault to a rejected request.

Observed results:

- Nondispatch leaves the runner unchanged
- Accepted start loss leaves an owner whose token the client did not receive
- Accepted owned-event loss advances the sequence once; a duplicate cannot recover the reply today
- Accepted finish loss releases the session but loses the client's completion evidence
- Cancellation loss leaves different server states depending on the injection boundary
- Wrong owners, changed bodies, duplicate attempts, idle expiry, and restarts preserve the tested isolation boundaries
- Interrupted bodies close correctly and return sanitized transport errors
- No automatic retry or cleanup request occurs after the injected failures

These findings characterize the current service. They do not prove the [proposed recovery contract](../../response-loss-recovery.md).
The contract's cache, byte reservation, negotiation, terminal receipts, and client retries remain unimplemented.
No production Python module, model, final-test observation, or service profile changed.
No training, GPU operation, external server, or real network fault experiment was used.

Reproduce the focused check:

```bash
uv run --locked --no-sync python -m pytest -q tests/test_http_response_loss.py
```

The full local JUnit file remains at `artifacts/response-loss-contract-2026-12-15/synthetic-tests.xml`.
Next: implement the optional server receipt with synthetic resource and lifecycle checks before enabling client retries.
