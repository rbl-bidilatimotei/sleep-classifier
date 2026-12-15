# Bounded client recovery

`RecoveringSessionClient` implements the client portion of [recovery contract revision 1](response-loss-recovery.md).
It is a separate opt-in module. Existing replay clients, their YAML files, and their published reports keep their current behavior.
The server implementation, model, event schemas, service configurations, and final-test reservation stay fixed.

## The client guarantee

One client instance owns one frozen, complete input plan and one local session generation.
Every owned event has at most two application exchange attempts: its original request and one possible retry.
The client serializes each event once. Both attempts use the original bytes, ownership headers, sequence, and origin.
The HTTP transport disables connection retries and redirects. Environment proxies and cookie state are not used.

```mermaid
sequenceDiagram
    participant C as Recovering client
    participant S as Receipt-enabled service
    C->>S: Start with owned-v1 negotiation
    S-->>C: Valid start record and matching mode acknowledgement
    C->>S: Owned event n, frozen bytes
    S--xC: Accepted reply lost
    C->>S: Sole retry, same bytes and headers
    S-->>C: Retained reply, next_sequence n+1
    C->>C: Validate and release records once
```

A valid start must acknowledge `X-Response-Recovery: owned-v1` and `X-Response-Replayed: false`.
An older server without acknowledgement causes this client to stop. It does not silently fall back or retry start.
The existing unnegotiated replay client remains available for legacy behavior.

## Retry and stop policy

| Outcome | Client action |
| --- | --- |
| Owned transport failure with no observed rejection | Retry once after a valid start acknowledgement |
| Owned 200 response with invalid JSON | Retry once using the frozen original request |
| Second delivery or JSON failure | Stop; no third send or speculative cleanup |
| Any observed non-200 status | Stop, even if the response body is malformed or interrupted |
| Missing or incorrect recovery metadata | Stop without retry |
| Wrong owner, next sequence, bundle identity, or invalid records | Stop without retry |
| Redirect, unsupported encoding/media type, oversized reply, or local unexpected error | Stop without retry |
| Start delivery or validation failure | Stop without retry |
| Explicit cancellation delivery failure | Stop without retry |
| Invalid local ordinal or concurrent operation | Reject locally without another request |

The raw-byte transport retains the observed HTTP status when decoding fails.
This prevents an unreadable 403, 409, 422, 429, 500, or 503 response from becoming a retry.
Unknown pre-header delivery outcomes remain ambiguous. The sole retry can therefore reach a server which already accepted the event.
The server's exact receipt lookup prevents reexecution in that case.

On a retry, either replay flag can be valid.
`true` means the server returned a receipt. `false` can mean the original request never arrived and the retry was accepted first.
A first-attempt reply claiming replay is rejected. Missing, duplicate, wide, or invalid metadata is not interpreted as a capability.

## Validation and deduplication

The client reuses `SessionReplyValidator` for ownership, source identity, schema, chronology, counts, and terminal integrity checks.
The expected manifest must come from the caller's verified bundle metadata. The client never loads model weights or verifies its own runtime.
An advertised identity and reported integrity remain server claims; this feature adds no remote attestation.

Only a completely validated reply can advance `accepted_events` or release records.
The response-deadline check also runs before committing visible progress.
Invalid replies do not produce partial prediction lists.

Call `submit(sequence)` with the original input ordinal.
A repeated confirmed ordinal returns an empty list without network access.
This uses the instance's local generation and confirmed ordinal, not reusable participant or session names.
No unbounded response history or set of output records is retained.
Once finish succeeds, confirmed ordinals remain suppressed until the client is closed.

This is process-local at-most-once record release, not a transaction with the caller's output sink.
A caller crash after acknowledgement can lose application processing.
Durable consumers still need their own run identity and transactional or idempotent storage policy.
This client does not offer resume across processes or recreate an interrupted generation.

## Bounds and deadlines

The complete plan contains at most 10,000 flat v1 inputs.
The client checks record widths before copying or serializing them.
Each frozen body is at most 4,096 bytes. The decoded response is at most one MiB, or a smaller caller-selected limit.
The input plan, validator snapshot, and serialization copies consume memory beyond those individual wire limits.
The API is intended for bounded session replay; it is not an unlimited streaming ingestion API.

One mutation can be in flight. Concurrent submit or cancellation returns `client_busy` without queuing another operation.
Each operation's thirty-second deadline starts before its original send.
The sole retry gets only the original remaining window. Deadline equality is expired.
The per-phase socket timeout is positive, finite, and at most thirty seconds.
Response consumption checks the deadline before reading and between chunks.
The client also checks it after response and record validation.

These checks do not provide a hard wall-clock interrupt for a blocked network read or local validation.
A blocking phase can end after the deadline, but no later retry or visible progress commit is allowed.
The server independently enforces receipt and idle deadlines, which can expire earlier than the client's window.

## Cancellation and local cleanup

`cancel()` is explicit and available only for an acknowledged, active, unambiguous generation.
It sends exactly one DELETE with the known next sequence. It never uses the owned-event retry loop.
A successful cancellation releases local credentials without claiming model completion.

After any unresolved request failure, the client refuses further submits and cancellation.
It never guesses the server's next sequence.
Closing the client releases local transport resources; it does not send DELETE or invent terminal records.
Start loss can leave an unknown owner on the server. Use the existing idle-expiry recovery path before a fresh start.

The client drops application references to tokens and input bytes after completion, cancellation, failure, or close.
This is not secure memory erasure. No credentials, inputs, or replies are exported automatically.
Operational logs contain only event ordinals, record counts, and retry stages.

## Reproduce the synthetic checks

Install the locked CPU dependencies:

```bash
uv sync --locked --inexact --group service --extra cpu
```

Run the focused client suites:

```bash
uv run --locked --no-sync python -m pytest -q \
  tests/test_recovering_session_client.py \
  tests/test_client_recovery_integration.py \
  tests/test_http_transport_recovery.py
```

Policy tests use an in-memory peer and a virtual clock. They forbid networking, model loading, and runtime verification.
They cover negotiation, exact requests, retry limits, explicit errors, deadlines, cancellation, deduplication, and concurrent calls.

The integration tests use actual routers, session service, receipts, and an isolated random-weight CPU checkpoint.
They lose sensor, prediction-emitting progress, and terminal replies after real server acceptance.
The client recovers with one extra request, releases outputs once, and matches direct predictions and integrity.
The server runner sees only the original 76 events. The observer never restores a model.
These are synthetic checks, not a live audit of the frozen evaluation bundle or a real-network reliability measurement.

No training, GPU, dataset, or final-test observation is used. No notebook is required for this deterministic library milestone.

## Operator integration example

Use this only after selecting a compatible running service and its matching source-runtime bundle.
The placeholder below is not a request to change or export the fixed model.

```python
import logging
from pathlib import Path

from sleep_classifier.bundle_loader import inspect_bundle
from sleep_classifier.http_replay_validation import load_replay_events
from sleep_classifier.recovering_session_client import RecoveringSessionClient

logger = logging.getLogger("recovery_example")
expected = inspect_bundle(Path("/path/to/matching-evaluation-bundle"))
events = load_replay_events(Path("examples/raw-session/session.jsonl"), 1000, 4096)

with RecoveringSessionClient("http://127.0.0.1:8000", expected, events) as session:
    for sequence in range(session.event_count):
        records = session.submit(sequence)
        logger.info("Confirmed sequence=%d records=%d", sequence, len(records))
```

The example releases token-free records to its caller but adds no evidence-publication format.
Do not pass recovered results to the old acceptance reporter as if it still made zero retries.
Existing report schemas and source hashes remain unchanged.

Next: prepare a dedicated frozen CPU operator audit with matching source-runtime packaging and explicit recovery counters.
Use fresh evidence paths. Keep the final test reserved, and do not weaken the bundle loader to fit a different service revision.
