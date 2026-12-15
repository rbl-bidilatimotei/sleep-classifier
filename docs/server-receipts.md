# Optional server receipts

This milestone implements the server portion of [recovery contract revision 1](response-loss-recovery.md).
Existing clients remain unchanged. They do not negotiate recovery or retry automatically.
The model, raw-event schemas, normal service configuration, and reserved final test stay fixed.

A receipt stores the exact successful reply for the latest accepted owned event.
An exact retry returns those saved bytes without running inference again.
The feature is local to one application, process, and worker. It is not durable delivery.

## Selection and wire behavior

Send `X-Response-Recovery: owned-v1` on start to select recovery for that session.
Require the matching response header before treating negotiation as successful.
Every subsequent owned event must use that mode.
Requests without negotiation retain the existing duplicate-rejection behavior.
A session cannot switch modes after start.

| Request | Successful reply |
| --- | --- |
| Negotiated start | Mode acknowledgement and `X-Response-Replayed: false`; no start receipt |
| New negotiated owned event | Mode acknowledgement, original JSON body, and `X-Response-Replayed: false` |
| Exact retained owned retry | Same status and JSON bytes, with `X-Response-Replayed: true` |
| Legacy request | Existing JSON format and no recovery response headers |

Start and cancellation are not replayable.
Finish is replayable through a terminal receipt after its runner is released.
The terminal lookup requires the original owner token, sequence, and exact finish request bytes.
A successful fresh start invalidates the previous generation's terminal receipt.

The request identity fixes the method and route to `POST /v1/events`, with the exact negotiated mode.
It also includes the owner token, event sequence, and original identity-encoded JSON body bytes.
Different JSON whitespace or key order fails to match.
Recovery requests reject query parameters, duplicate identity headers, invalid JSON, and unsupported media types or encodings.
Ownership checks precede any returned cached result. Rejections never disclose cached content or another owner's progress.

## Storage and output bounds

One live receipt retains at most 4,096 request bytes and 1,048,576 response bytes.
The operator's smaller `max_line_bytes` still applies.
The receipt holds no runner, tensor, model copy, or durable file.
Credential, input, and reply fields are excluded from receipt representations.
Normal operational messages contain no receipt bodies or tokens.

`ReplyReservation` derives an output bound from the fixed local v1 record schemas.
It counts the maximum records for the selected operation, including the final finish summary.
Sensors reserve only the envelope. Start reserves one record. Watermarks reserve the configured epoch cap.
Finish reserves that cap plus one summary.

The derivation includes every object key, container delimiter, fixed value, array bound, and bounded string.
UTF-8 JSON uses at most six bytes per supported string character, including control-character escapes.
Numeric fields reserve 384 bytes. The serializer rejects integers above 1,024 bits and nonfinite numbers.
Supported v1 runner counters stay far below that width under the existing event, buffer, and epoch limits.
The envelope receives 2,048 additional bytes for keys, token, sequence, and delimiters.
The normal 128-epoch finish reserves **833,582 bytes**, below the one-MiB response limit.

The reservation is allocated before the runner can change state.
An excessive output plan or allocation failure returns `429 recovery_capacity_unavailable` without advancing the sequence.
The previous receipt remains recoverable after that rejection.
This is conservative: a large configured epoch cap can fail even when a particular progress event would emit few records.

Serialization checks primitive widths and container sizes before generating bounded chunks.
It writes into the reserved bytearray and checks each write boundary.
It never builds an oversized whole reply merely to measure it.
An unexpected output or serialization failure after runner progress is terminal: clear the session and receipt, then return a safe error.
Do not reconstruct the reply by repeating model work.

One pending reservation can coexist with the previous receipt while a new operation runs.
Temporary serializer and HTTP response copies also consume memory.
The receipt cap therefore does not describe total process memory or eliminate the need for existing connection limits.

## Expiry and invalidation

Recovery is valid for at most 30 monotonic seconds after original acceptance.
An active session's original idle deadline can end recovery earlier.
Exact deadline equality is expired.
Replays do not extend either deadline, advance a sequence, or consume an event budget.
Ready checks and rejected requests also do not extend deadlines.

Expiry is checked on access and service operations. No background cleanup timer runs.
A receipt can remain in memory until a later operation removes it, but it cannot be replayed after its deadline.

The next accepted owned event replaces the receipt.
Cancellation, successful fresh start, terminal runner failure, close, reload, or restart invalidates it.
Safe runner rejections preserve the preceding successful receipt.
An expired or replaced sequence can never execute again through the receipt path.

All receipt checks, runner mutations, serialization, and publication use the existing nonblocking mutation lock.
Concurrent operations return `409 session_busy`.
Readiness can remain available while inference holds the lock; it does not inspect or refresh the receipt then.

## Test the server portion

Install the locked CPU test dependencies:

```bash
uv sync --locked --inexact --group service --extra cpu
```

Run the focused synthetic suites:

```bash
uv run --locked --no-sync python -m pytest -q \
  tests/test_server_receipts.py \
  tests/test_http_receipts.py \
  tests/test_http_receipts_inference.py
```

The route tests reuse the recording-runner fault harness and a virtual clock.
They cover negotiation, exact bytes, fixed expiry, ownership, replacement, cancellation, failures, and concurrent finish ordering.
They inject loss during original and replayed replies. No production client performs an automatic retry.

The separate inference test uses only an isolated random-weight checkpoint on CPU.
It submits the checked-in synthetic example, then requests each owned reply twice.
Prediction and completion records match direct execution. Runner calls equal original event count, including after finish.
The production loader and validated-device guard remain unchanged. The CPU resolver substitution exists only in test fixtures.

The legacy fault suite also remains in CI. It verifies that unnegotiated traffic still rejects duplicate sequences.
No notebook is required for these deterministic server contracts.

## Interpretation and next step

These are synthetic server checks, not a live frozen-bundle operator audit or a real-network reliability measurement.
Existing saved CPU service evidence remains historical evidence for its matching source revision.
Do not use the older frozen bundle with a different source-runtime wheel by bypassing the loader guard.
No bundle export, training, GPU operation, or final-test observation is part of this milestone.

The separate [bounded recovering client](bounded-client-recovery.md) now validates negotiation, preserves exact bytes, and deduplicates received records.
It stops after one failed retry and never guesses sequences or sends speculative cleanup.
Existing replay and audit clients remain unchanged. Next: an opt-in frozen CPU operator audit with matching source-runtime packaging.
