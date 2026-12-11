# Bounded HTTP session lifecycle safety audit

The successful replay and offline verifier cover completed sessions. This audit checks rejected mutations and explicit owner cancellation.
It keeps the model, public API, and reserved final test fixed.
The observer reads bundle metadata without restoring a checkpoint.

## Fixed sequence

After readiness, the client makes eleven requests. The maximum is twelve requests including readiness.
Both synthetic sessions have zero duration. No sensor events or prediction epochs are requested.

| Case | Expected response |
| --- | --- |
| Initial owner starts at sequence 0 | 200 with matching bundle and checkpoint identity |
| A competing caller starts | 409 `session_active` |
| A wrong owner submits finish | 403 `invalid_owner` |
| The owner submits future sequence 2 | 409 `sequence_conflict` |
| The owner submits stale sequence 0 | 409 `sequence_conflict` |
| A wrong owner requests cancellation | 403 `invalid_owner` |
| The owner cancels with future sequence 2 | 409 `sequence_conflict` |
| The owner cancels with correct sequence 1 | 200 `cancelled` |
| The former owner submits finish | 409 `no_active_session` |
| A fresh recovery session starts | 200 with matching identity |
| The recovery session finishes at sequence 1 | 200 with zero emitted epochs and clean reported integrity |

Exact negative error bodies must match. A matching status alone is insufficient.
Correct cancellation at sequence one verifies that preceding rejected probes did not advance the active owner's sequence.
Cancellation does not fabricate a completed session. Only the fresh recovery session receives a normal terminal record.

## Run the audit

1. Start a dedicated idle CPU server with the retained matching bundle and image.
2. Follow the [container startup procedure](http-session-replay.md#start-the-matching-service).
3. Check `configs/http-lifecycle-audit.yaml` against that server and local expected bundle.
4. Use a fresh output directory for an intentional new audit.
5. Run the explicitly enabled command.

```bash
uv run --locked --no-sync --group service --extra cpu python -u \
  -m sleep_classifier.http_lifecycle_audit --config configs/http-lifecycle-audit.yaml --run
```

Alternatively, enable `RUN_AUDIT` in notebook 52 after server startup.
The notebook skips submission when evidence already exists. The direct CLI rejects existing output unconditionally.
The default notebook leaves setup and live requests disabled. Report generation skips those operation cells.

The retained CPU image is `sleep-classifier:cpu-754533ad9492` for the default bundle.
The audit-client revision can differ. The server still requires its exact export runtime; do not disable that guard.
No new export, training, GPU use, or final-test observation access is required.

## Evidence and recovery

Local validation and readiness failures create no output directory.
After the first start attempt, an unexpected failure retains a sanitized partial report and stops.
The report contains fixed case names, expected and actual statuses, bounded request counts, and advertised bundle identity.
It omits tokens, request headers, arbitrary error text, and response envelopes.
The successful recovery session supplies server-reported model integrity.

Planned owner cancellation is an explicit audit action. It is not exception cleanup.
An unexpected failure sends no automatic retry, cancellation, or cleanup request.
A lost reply can leave an active session. Recover the dedicated server explicitly before another audit.
A competing existing session is left untouched if the initial audit start fails.
Stop your dedicated container after testing. Preserve failed evidence and select a fresh output path for the next attempt.

The report is protocol evidence, not independent remote executable, device, or model attestation.
This sequential audit does not exercise idle expiry, parallel races, sensor prediction accuracy, or durable lost-response recovery.
All production endpoint, feature, and model contracts remain unchanged.

## Shared HTTP transport

The replay client and lifecycle audit share bounded JSON decoding and origin validation.
The helper rejects redirects, compressed replies, malformed JSON, nonfinite values, and oversized responses.
It returns bounded status and payload to each caller's separate policy.
The original replay client keeps its existing status mapping and strict output publication.
Clients disable environment proxies and redirects. Tokens remain in memory. Neither client retries automatically.
