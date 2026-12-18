# Deployment and API readiness review

## Decision

**Proceed with a controlled, loopback-only CPU evaluation using the retained, audited runtime and bundle.**
The service supports one active session in one process. Keep public, multi-user, and clinical deployment out of scope.
The existing routes cover the evaluated client flow. Keep the v1 API as it is for this handoff.

The evidence covers development-data parity and controlled service behavior.
The final test is reserved. The review did not rerun inference with the frozen bundle.

## Evidence and limits

| Area | Verified evidence | Release limit |
| --- | --- | --- |
| CPU inference | The frozen fold-01 model passed Linux CPU parity on 4,587 development epochs, with zero class disagreements. [Linux CPU audit](experiments/cpu-bundle-validation-2026-12-07/README.md) | The validated device and source revision are part of the bundle contract. A new target or artifact pairing needs its own acceptance evidence. |
| HTTP lifecycle | The loopback replay accepted 76 events and emitted two predictions and one coverage skip. Eleven lifecycle cases passed. The timed idle audit verified expiry and a fresh session. [Service acceptance](experiments/service-acceptance-operator-2026-12-11/README.md) · [Idle audit](experiments/http-idle-response-operator-2026-12-14/README.md) | The audited service stores its active session in one process. Restart discards it. |
| Reply loss | One negotiated retry recovered the exact saved reply. Both runs released the same ordered records with zero duplicates. [Frozen CPU recovery audit](experiments/cpu-recovery-operator-2026-12-16/README.md) | The operator audit covers one controlled fault. Use the contract for the full list of replay and invalidation rules. |
| Handoff | A clean checkout verified the reproducible ZIP. The release record pins the source revisions and digests. [Offline acceptance release](experiments/offline-acceptance-release/README.md) | The ZIP contains evidence. Obtain the matching runtime and bundle separately. |

The baseline CPU audit used revision `754533ad9492`. The recovery audit used `3e274662d0e2` and the same checkpoint digest.
The [release record](experiments/offline-acceptance-release/release.json) identifies the exact artifacts.
A passing wheel or CI run on the review branch does not validate that wheel with a historical bundle.
The [reviewer demo](demo/README.md) presents grouped development scores and the saved service audit.

## API for the first client

| Route | Client contract |
| --- | --- |
| `GET /healthz` | Check process liveness. The Docker health check uses this route. |
| `GET /readyz` | Require 200 before sending start. A 503 indicates an unavailable service. A 200 does not reserve a session slot. |
| `POST /v1/events` | Use the [versioned event schema](../schemas/raw-session/v1/event.schema.json). Start at sequence 0 without an owner token. Send the returned token and next sequence with each later event. A successful reply returns ordered [output records](../schemas/raw-session/v1/output.schema.json). Sensor events can return no records. Watermarks and finish can emit epoch results. |
| `DELETE /v1/session` | Cancel with the current owner token and acknowledged next sequence. Use finish via `POST /v1/events` for normal completion. |

Keep one event request in flight. Handle HTTP 409 as a conflict. Inspect the error code before deciding the next action.
Use the [error map](local-service-and-ci.md#error-policy) for other application responses.
Use the JSON schemas and [session guide](raw-session-inference.md) for client integration.
The interactive OpenAPI page lists routes. The raw `Request` handler leaves the event body fields out of OpenAPI.

The [recovering client](bounded-client-recovery.md) negotiates `X-Response-Recovery: owned-v1` on start.
After acknowledgement, it can retry an ambiguous owned event once with the exact request bytes.
The server retains one receipt for up to 30 seconds. Idle expiry or a later successful event can invalidate it sooner.
Start and cancellation replies remain outside recovery. Stop after an unresolved result.
See the [response-loss contract](response-loss-recovery.md) for restart and invalidation rules.

## Operator acceptance and rollback

Use the [final CPU handoff](final-cpu-handoff.md) to run the smoke test and rehearse rollback.

1. Select the audited CPU runtime, bundle, and service config from the release evidence.
2. Verify the wheel and bundle pairing with the [recovery package procedure](frozen-cpu-recovery-audit.md#prepare-a-matching-pair).
3. Start one worker on loopback with the [read-only Docker mounts](frozen-cpu-recovery-audit.md#start-the-matching-docker-service).
4. Check `/healthz` and `/readyz` separately. Stop if readiness fails.
5. Run the synthetic session from the [HTTP replay guide](http-session-replay.md#run-the-client) on a dedicated instance.
6. Verify the bundle identity in the start record. Check ordered outputs and completion.
7. For recovery acceptance, run the [matching operator audit](frozen-cpu-recovery-audit.md#run-notebook-60) with a fresh run identifier.

Reuse a retained verified package for these checks. The linked packaging guide also has separate export commands.
If a candidate fails, stop new sessions. Let the active client finish or cancel if the sequence is known.
Restore the previous verified image, bundle, and config together. Repeat the readiness and synthetic session checks.
Start a new session after restart. An old ownership token or receipt cannot resume it.

## Gates for wider use

| Decision owner | Required evidence before deployment |
| --- | --- |
| Deployment owner | Name the target, image digest, bundle, config, and client. Run smoke, recovery, and rollback checks on that exact target. |
| Client and service owners | Agree whether one active session and process-local recovery meet the use case. Specify concurrency, latency, request deadlines, and restart behavior. Measure the target workload against those limits. |
| Security and privacy owners | Approve the trust boundary, caller authentication, transport protection, data retention, and log handling before real sensor data leaves loopback. The session token proves session ownership only. |
| Operations owner | Set alert thresholds and document who can stop or roll back the service. Confirm that probes and logs report failures without exposing tokens or sensor payloads. |
| Model owner | Define criteria for the intended use before any decision to open the reserved final test. Keep that evaluation separate from engineering acceptance. |

Use the agreed client and target to decide any API changes. For example, typed OpenAPI bodies can support generated clients if needed.
Multiple simultaneous sessions or recovery across restart would require a new state and ownership design.

## Repeat the source-level review checks

Run these commands from the repository root with the locked CPU service environment.

```bash
uv run --locked --no-sync python -m pytest -q \
  tests/test_http_service.py tests/test_http_receipts.py \
  tests/test_recovering_session_client.py tests/test_recovery_package.py \
  tests/test_cpu_recovery_audit.py tests/test_ci_contract.py
```

These checks use synthetic inputs. They require no dataset, frozen checkpoint, or GPU.
