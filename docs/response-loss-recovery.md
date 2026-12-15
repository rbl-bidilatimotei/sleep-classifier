# Response-loss recovery contract

Contract revision: 1, proposed on 2026-12-15.

This document defines the first bounded recovery feature. It does not enable that feature.
The current service rejects duplicates and has no response cache. The existing clients still make one request per operation.
This PR adds controlled fault tests around the real HTTP routes and session service.
The tests replace model execution with a recording fake. They do not measure prediction quality or network reliability.

## The failure we need to handle

An HTTP request and its response cross different failure boundaries.
The service can accept an event before the client receives its reply.
A timeout therefore does not prove that the event failed.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Session service
    C->>S: Owned event, sequence n
    S->>S: Apply event and advance to n+1
    S--xC: Reply lost
    Note over C: Outcome is unknown
    C->>S: Same event, sequence n
    S-->>C: Current behavior: 409 sequence_conflict
```

The client must not guess the next sequence. It must not infer completion from an absent session.
The fault harness knows where it interrupted delivery. A normal client does not have that knowledge.

## Observed behavior in this PR

| Fault | Server state | Client observation | Current recovery limit |
| --- | --- | --- | --- |
| Before dispatch | No mutation | Transport failure | The harness alone proves nondelivery |
| Accepted start, reply lost | Owner exists | No acknowledged token | Wait for idle expiry before a fresh start |
| Accepted sensor or watermark, reply lost | Sequence advances once | No acknowledged next sequence | Exact duplicate returns 409 |
| Accepted finish, reply lost | Session released | No acknowledged completion records | Duplicate cannot retrieve the result |
| Accepted cancellation, reply lost | Session released | Cancellation outcome unknown | Missing session does not prove completion |
| Restart after acceptance | In-memory session lost | Old token cannot resume | A new session is independent |

The production bounded decoder reports `http_transport_failed` for these transport exceptions.
It closes an interrupted response and does not retry or cancel automatically.
Rejected duplicate attempts do not extend idle time.
An unknown owner receives no cached result or progress information.

## Proposed first implementation

Scope the feature to one process, one worker, and the latest successful owned `POST /v1/events` operation.
This includes sensors, watermarks, and finish. Start and `DELETE /v1/session` remain outside the replay guarantee.
Keep the raw-event schema, model bundle, causal features, and prediction rules unchanged.

### Explicit negotiation

The proposed request header is `X-Response-Recovery: owned-v1`.
The client sends it on start and subsequent owned events.
The upgraded server echoes that exact header in successful opted-in replies.
The client enables recovery only after it validates a successful start reply and the echoed mode.
An older server can ignore an unknown header. Missing acknowledgement therefore means recovery is unavailable.
An opted-in session requires the same mode on later requests. Mode changes must fail before mutation.
Requests without negotiation retain the current behavior. No existing notebook enables retries through a dependency update.

The header names are proposed wire fields, not deployed API capabilities.
The next PR must implement and test negotiation before any client retries are enabled.

### One bounded receipt

A receipt is the saved successful HTTP reply plus the exact request identity that produced it.
It is a process-local memory record, not a durable event log.

| Property | Proposed bound or rule |
| --- | --- |
| Capacity | One receipt per application instance |
| Request bytes | At most 4,096 bytes and no more than the existing `max_line_bytes` |
| Response bytes | At most 1,048,576 bytes, including returned records and ownership token |
| Recovery lifetime | At most 30 monotonic seconds after original acceptance |
| Active-session lifetime | Also limited by the original idle deadline |
| Terminal finish receipt | Same 30-second bound; no active session is retained |
| Persistence | None; do not write tokens, request bodies, or replies to evidence files |

Reject larger opted-in bodies before mutation. Keep the existing body policy for requests without recovery negotiation.
The request identity includes the owner token, sequence, method, route, negotiated mode, and exact identity-encoded body bytes.
Validate bounded headers, JSON, media type, and encoding before lookup.
Compare ownership credentials safely before returning any result. Do not use a body digest as ownership proof.
Retain exact body bytes within the bound. Different whitespace counts as a different request.
The client retains the original serialized request while its outcome remains unresolved.

Return the original status and body for an exact match. An additional `X-Response-Replayed: true` header can identify replay.
Replaying must not invoke the runner, advance a sequence, consume an event budget, or extend any deadline.
Treat the receipt as expired when monotonic time reaches its deadline, including exact equality.
The original reply can contain predictions. Receiving it twice must not apply those predictions twice in the client.
Client deduplication uses its local session generation and event sequence, not a reusable participant or session name.

### Matching and invalidation order

1. Acquire the existing nonblocking mutation lock.
2. Expire the original session and receipt deadlines using monotonic time.
3. Validate request bounds, mode, owner, and exact request identity.
4. Return a valid matching receipt without executing the event again.
5. Otherwise apply the existing owner and next-sequence checks.
6. Reserve bounded receipt capacity before an opted-in operation can mutate the runner.
7. Publish the successful result and receipt under the same lock.

Terminal finish needs an explicit receipt lookup before the usual missing-active-session rejection.
That lookup still requires the retained owner token and exact original request.
The service must not resurrect the finished runner.

| Operation or boundary | Receipt rule |
| --- | --- |
| Next successfully accepted owned event | Replace the previous receipt |
| Successful finish | Replace with one terminal receipt; release the active runner |
| Successful fresh start | Remove any terminal receipt from the preceding generation |
| Successful cancellation | Remove the receipt and active session |
| Session idle expiry | Remove the active receipt and session |
| Receipt deadline | Remove the receipt; retain an otherwise active session |
| Rejection, busy request, readiness, or exact replay | Never extend receipt or session deadlines |
| Terminal runner failure | Clear session and receipt; never replay a partial result as success |
| Close, reload, or process restart | Clear all receipts; no recovery promise crosses that boundary |

An unavailable receipt must never cause an old sequence to execute again.
Use the existing safe 403 or 409 policy after invalidation. Do not expose whether another owner's receipt exists.
Do not silently enable a fallback across processes, workers, devices, or runtime revisions.

### Bounded output and failure handling

The implementation must establish a conservative serialized-output bound before executing an opted-in operation.
The existing epoch cap alone does not establish a byte bound.
If the bound cannot fit, reject before mutation. Keep the current sequence and activity time.
Receipt allocation failure must also occur before mutation.
Never build an unbounded response merely to measure its size.
The receipt-storage cap does not represent a bound on total process memory or serialization overhead.
Do not evict an unresolved receipt merely because a rejected request arrives.

An unexpected failure after mutation remains terminal and ambiguous.
Clear the session and receipt, return a safe error, and retain no success claim.
Do not roll back or reexecute model work to reconstruct the reply.
The implementation must test allocation, serialization, and runner failures separately.

### Client behavior

1. Keep one owned mutation in flight.
2. Validate the start acknowledgement before enabling the negotiated recovery mode.
3. Retain the exact request bytes, owner token, and acknowledged sequence privately.
4. Retry at most once after an ambiguous transport or response-decoding failure.
5. Send the same bytes and headers within the original recovery lifetime.
6. Accept only the expected owner, next sequence, negotiated mode, and valid bounded records.
7. Apply a valid reply once for that local session generation and sequence.
8. Stop after a second failure or an unavailable receipt.

A local retry deadline starts before the original send. A delayed response must not create a new retry window.
Socket timeouts can still make a deadline unattainable. The server independently enforces receipt expiry.
Do not retry 403, 409, 422, 429, 500, or 503 responses automatically.
Do not follow redirects or switch origins, workers, or service generations.

Never guess a sequence to cancel an ambiguous owned event.
First recover its exact reply, or stop and use the existing idle-expiry recovery path.
A lost start reply still lacks an acknowledged owner token. Do not retry start automatically.
A lost cancellation reply remains unresolved. Do not claim completion or send speculative cleanup.

## Fault tests available now

Run the focused suite:

```bash
uv sync --locked --inexact --group service --extra cpu
uv run --locked --no-sync python -m pytest -q tests/test_http_response_loss.py
```

The tests use `TestClient`, the real app factory, real routers, real `SessionService`, and the production bounded JSON decoder.
`ResponseLossRelay` bridges an in-memory HTTP client to those routes.
It injects one fault before dispatch, after successful acceptance, or during response-body consumption.
The recording runner supplies no predictions or model-integrity claims.
The fixture forbids network transport, model loading, and runtime verification.

| Evidence | Current test |
| --- | --- |
| Healthy relay control | `test_healthy_delivery_control_preserves_real_sequence_and_completion` |
| Proven nondispatch | `test_loss_before_dispatch_does_not_mutate_or_retry` |
| Lost start token | `test_lost_start_leaves_no_client_owner_and_requires_expiry` |
| Owned acceptance and duplicate rejection | `test_lost_owned_reply_advances_once_but_cannot_be_recovered_today` |
| Lost terminal records | `test_lost_finish_reply_loses_completion_evidence_without_reexecution` |
| Cancellation ambiguity | `test_lost_cancellation_has_distinct_server_outcomes_and_no_automatic_cleanup` |
| Rejected-attempt nonrefresh | `test_repeated_owned_request_does_not_refresh_idle_after_reply_loss` |
| Owner isolation | `test_wrong_owner_cannot_use_ambiguous_request_as_progress_or_ownership_probe` |
| Restart boundary | `test_restart_discards_ambiguous_session_and_prevents_old_owner_reuse` |
| Stream cleanup and sanitized error | `test_partial_reply_is_closed_without_returning_a_success_or_private_exception` |
| Changed-body rejection | `test_changed_body_cannot_replace_the_event_whose_reply_was_lost` |
| Terminal owner isolation | `test_lost_finish_owner_cannot_reach_a_replacement_session` |
| Acceptance fault control | `test_fault_requires_real_acceptance_and_cannot_turn_a_rejection_into_loss` |

These are current-behavior characterization tests. They do not prove that the proposed cache works.
Tests which currently expect duplicate rejection will need explicit legacy and opted-in cases when recovery is implemented.
The harness lives under `tests/`. It cannot expose production fault switches or public debug routes.
CI selects this file explicitly and uses no datasets or GPU.
No notebook is needed for this deterministic contract milestone. The tests are the reproducible execution entry point.

## Required implementation tests, not yet passed

- Negotiated and legacy behavior, including an older server without the acknowledgement header
- Exact active and terminal receipt recovery without extra runner calls
- Different body bytes, wrong token, changed mode, changed sequence, and cross-session isolation
- Exact byte-cap boundaries and pre-mutation capacity rejection
- Fixed receipt expiry, session expiry, and nonrefresh under replay and rejected requests
- Replacement, cancellation, fresh start, terminal failure, reload, and restart invalidation
- One in-flight client mutation, one bounded retry, exact-byte reuse, and client record deduplication
- Loss during the original reply and during the replayed reply
- Allocation and serialization failures, including unexpected failures after runner progress
- Busy requests and finish-versus-new-start interleavings under the existing lock
- No token or sensor data in errors, logs, receipts exported as evidence, or HTTP URLs

## Delivery order

This PR finishes the contract and current failure controls.
The next PR should implement the optional server receipt with synthetic tests. Keep clients unchanged during that step.
A later PR should add the bounded client retry and a frozen CPU operator audit.
Retain the matching source-runtime wheel for each operator audit. Do not weaken the bundle loader to run a newer service revision.
Do not re-export a bundle or rebuild the fixed model as part of this contract review.

This is bounded process-local recovery, not durable exactly-once delivery.
It does not survive restart or prove that a client processed a returned prediction.
The model, final-test reservation, normal service profile, and existing evidence stay fixed throughout this milestone.
