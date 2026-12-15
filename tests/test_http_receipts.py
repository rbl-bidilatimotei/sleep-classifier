import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any
from unittest.mock import Mock

import httpx2 as httpx
import pytest
from http_response_loss_support import LossHarness, event, finish, sensor, start
from test_http_response_loss import harness as harness

from sleep_classifier import service_sessions
from sleep_classifier.http_transport import HTTPReplayError
from sleep_classifier.server_receipts import RECOVERY_MODE, ReplyReservation
from sleep_classifier.service_sessions import ServiceError


def post(
    harness: LossHarness, payload: dict[str, Any], sequence: int, token: str | None = None,
    body: bytes | None = None, mode: str | None = RECOVERY_MODE,
) -> httpx.Response:
    """Send one explicit test operation without modifying any production client.

    Args:
        harness (LossHarness): Isolated real HTTP composition with a recording runner.
        payload (dict[str, Any]): Synthetic version-one event.
        sequence (int): Caller-selected event sequence.
        token (str | None): Owner token from an acknowledged start.
        body (bytes | None): Optional exact original or deliberately changed bytes.
        mode (str | None): Negotiated mode or absent legacy header.
    """
    headers = {"Content-Type": "application/json", "X-Event-Sequence": str(sequence)}
    if token is not None:
        headers["X-Session-Token"] = token
    if mode is not None:
        headers["X-Response-Recovery"] = mode
    return harness.relay.server.post(
        "/v1/events", content=body if body is not None else json.dumps(payload).encode(),
        headers=headers,
    )


def owner(harness: LossHarness) -> str:
    """Start and validate the explicit acknowledgement without caching the start reply.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
    """
    reply = post(harness, start(), 0)
    assert reply.status_code == 200 and reply.headers["X-Response-Recovery"] == RECOVERY_MODE
    assert reply.headers["X-Response-Replayed"] == "false"
    return reply.json()["session_token"]


@pytest.mark.parametrize("payload", [sensor(), event("watermark", sensor="motion", time=0)])
def test_exact_owned_replay_returns_original_bytes_without_advancing(
    harness: LossHarness, payload: dict[str, Any],
) -> None:
    """Return the retained successful body without another runner call or event-budget increment.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        payload (dict[str, Any]): Synthetic sensor or progress input.
    """
    token = owner(harness)
    original = post(harness, payload, 1, token)
    replay = post(harness, payload, 1, token)
    assert original.status_code == replay.status_code == 200
    assert original.content == replay.content
    assert original.headers["X-Response-Replayed"] == "false"
    assert replay.headers["X-Response-Replayed"] == "true"
    assert harness.factory.runners[0].events == [start(), payload]
    assert post(harness, finish(), 2, token).status_code == 200


def test_terminal_reply_survives_runner_release_but_not_fresh_start(harness: LossHarness) -> None:
    """Replay finish without resurrecting its runner and isolate the next session generation.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
    """
    token = owner(harness)
    original = post(harness, finish(), 1, token)
    assert harness.service._session is None
    replay = post(harness, finish(), 1, token)
    assert replay.status_code == 200 and replay.content == original.content
    assert replay.headers["X-Response-Replayed"] == "true"
    assert harness.factory.runners[0].events == [start(), finish()]
    replacement = owner(harness)
    assert replacement != token
    assert post(harness, finish(), 1, token).status_code == 403
    assert harness.factory.runners[1].events == [start()]


def test_successful_next_event_replaces_the_only_receipt(harness: LossHarness) -> None:
    """Retain only the latest accepted owned reply instead of an unbounded response history.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
    """
    token = owner(harness)
    assert post(harness, sensor(), 1, token).status_code == 200
    second = event("heart_rate", time=1, heart_rate=61)
    assert post(harness, second, 2, token).status_code == 200
    assert post(harness, sensor(), 1, token).json() == {"error": "sequence_conflict"}
    assert post(harness, second, 2, token).headers["X-Response-Replayed"] == "true"
    assert harness.factory.runners[0].events == [start(), sensor(), second]


@pytest.mark.parametrize("change", ["body", "whitespace", "token", "sequence", "mode", "missing"])
def test_changed_request_cannot_retrieve_or_invalidate_the_receipt(
    harness: LossHarness, change: str,
) -> None:
    """Reject nonmatching requests without losing the exact original recoverable result.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        change (str): Request identity component altered by the test.
    """
    token = owner(harness)
    original = post(harness, sensor(), 1, token)
    payload = event("heart_rate", time=0, heart_rate=90) if change == "body" else sensor()
    body = b" " + json.dumps(payload).encode() if change == "whitespace" else None
    claimed = "wrong-owner" if change == "token" else token
    sequence = 0 if change == "sequence" else 1
    mode = "unknown" if change == "mode" else (None if change == "missing" else RECOVERY_MODE)
    rejected = post(harness, payload, sequence, claimed, body, mode)
    assert rejected.status_code in {400, 403, 409}
    replay = post(harness, sensor(), 1, token)
    assert replay.status_code == 200 and replay.content == original.content
    assert harness.factory.runners[0].events == [start(), sensor()]


@pytest.mark.parametrize("legacy_start", [True, False])
def test_mode_cannot_change_mid_session(harness: LossHarness, legacy_start: bool) -> None:
    """Keep negotiated recovery separate from legacy sessions without allowing silent upgrades.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        legacy_start (bool): Whether start omitted recovery negotiation.
    """
    first_mode = None if legacy_start else RECOVERY_MODE
    token = post(harness, start(), 0, mode=first_mode).json()["session_token"]
    changed_mode = RECOVERY_MODE if legacy_start else None
    assert post(harness, sensor(), 1, token, mode=changed_mode).status_code == 409
    assert harness.factory.runners[0].events == [start()]
    accepted = post(harness, sensor(), 1, token, mode=first_mode)
    assert accepted.status_code == 200
    if legacy_start:
        assert "X-Response-Recovery" not in accepted.headers
        assert post(harness, sensor(), 1, token, mode=None).status_code == 409


@pytest.mark.parametrize("terminal", [False, True])
def test_receipt_expires_at_exact_deadline_without_replay_refresh(
    harness: LossHarness, terminal: bool,
) -> None:
    """Preserve a fixed receipt deadline even when successful replays happen near expiry.

    Args:
        harness (LossHarness): Isolated real HTTP composition with virtual time.
        terminal (bool): Whether the receipt belongs to a released finish operation.
    """
    harness.service._settings = replace(harness.service._settings, idle_timeout_seconds=90)
    token = owner(harness)
    payload = finish() if terminal else sensor()
    harness.clock.now = 1
    assert post(harness, payload, 1, token).status_code == 200
    harness.clock.now = 30.999
    assert post(harness, payload, 1, token).headers["X-Response-Replayed"] == "true"
    harness.clock.now = 31
    assert post(harness, payload, 1, token).status_code == 409
    if not terminal:
        assert post(harness, finish(), 2, token).status_code == 200


def test_idle_expiry_precedes_receipt_lifetime_and_is_not_extended(harness: LossHarness) -> None:
    """Invalidate an active receipt at the original session deadline before its thirty seconds.

    Args:
        harness (LossHarness): Isolated real HTTP composition with a ten-second idle limit.
    """
    token = owner(harness)
    harness.clock.now = 1
    post(harness, sensor(), 1, token)
    harness.clock.now = 9
    assert post(harness, sensor(), 1, token).headers["X-Response-Replayed"] == "true"
    harness.clock.now = 11
    assert post(harness, sensor(), 1, token).json() == {"error": "no_active_session"}
    assert harness.service._receipt is None
    assert harness.factory.runners[0].events == [start(), sensor()]


@pytest.mark.parametrize("boundary", ["cancel", "close", "reload", "readiness_expiry"])
def test_lifecycle_boundaries_invalidate_the_receipt(harness: LossHarness, boundary: str) -> None:
    """Prevent stale reply recovery after cancellation, restart, or lazy session expiry.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        boundary (str): Successful operation which discards the original generation.
    """
    token = owner(harness)
    post(harness, sensor(), 1, token)
    if boundary == "cancel":
        assert harness.cancel(2, token)[0] == 200
    elif boundary == "readiness_expiry":
        harness.clock.now = 10
        harness.service.readiness()
    else:
        if boundary == "close":
            harness.service.close()
        harness.service.load()
    assert harness.service._receipt is None
    assert post(harness, sensor(), 1, token).status_code == 409


def test_start_reply_is_acknowledged_but_never_cached(harness: LossHarness) -> None:
    """Keep lost-start ownership recovery outside the negotiated owned-event feature.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
    """
    owner(harness)
    assert harness.service._receipt is None
    assert post(harness, start(), 0).status_code == 409
    assert len(harness.factory.runners) == 1


@pytest.mark.parametrize("point", ["after_acceptance", "during_body"])
@pytest.mark.parametrize("terminal", [False, True])
def test_manual_replay_recovers_a_lost_reply_without_client_changes(
    harness: LossHarness, point: str, terminal: bool,
) -> None:
    """Exercise the saved-reply path after controlled loss through the existing transport.

    Args:
        harness (LossHarness): Isolated real HTTP composition and one-shot fault relay.
        point (str): Controlled accepted-response loss boundary.
        terminal (bool): Whether finish released the runner before reply loss.
    """
    token = owner(harness)
    payload = finish() if terminal else sensor()
    headers = {"Content-Type": "application/json", "X-Event-Sequence": "1",
               "X-Session-Token": token, "X-Response-Recovery": RECOVERY_MODE}
    harness.relay.arm(point)
    with pytest.raises(HTTPReplayError, match="http_transport_failed"):
        harness.transport.request("POST", "/v1/events", payload, headers)
    assert harness.relay.attempts == 1
    status, recovered = harness.transport.request("POST", "/v1/events", payload, headers)
    assert status == 200 and recovered["next_sequence"] == 2
    assert harness.factory.runners[0].events == [start(), payload]
    assert harness.relay.attempts == 2


@pytest.mark.parametrize("failure", ["reservation", "receipt_allocation", "capacity"])
def test_pre_mutation_capacity_failure_preserves_sequence_and_previous_receipt(
    harness: LossHarness, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    """Reject unavailable capacity without accepting an event or evicting recoverable evidence.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        monkeypatch (pytest.MonkeyPatch): Scoped allocation-failure injection.
        failure (str): Reservation allocation, receipt allocation, or output-count overflow.
    """
    token = owner(harness)
    original = post(harness, sensor(), 1, token)
    if failure == "capacity":
        harness.service._settings = replace(
            harness.service._settings, max_epochs_per_event=1_000_000,
        )
    else:
        name = "ReplyReservation" if failure == "reservation" else "ServerReceipt"
        monkeypatch.setattr(service_sessions, name, Mock(side_effect=MemoryError("private value")))
    rejected = post(harness, finish(), 2, token)
    assert rejected.status_code == 429
    assert rejected.json() == {"error": "recovery_capacity_unavailable"}
    assert harness.factory.runners[0].events == [start(), sensor()]
    assert post(harness, sensor(), 1, token).content == original.content


@pytest.mark.parametrize("terminal", [False, True])
def test_post_mutation_serialization_failure_clears_session_and_receipt(
    harness: LossHarness, monkeypatch: pytest.MonkeyPatch, terminal: bool,
) -> None:
    """Treat unexpected serialization failure as terminal instead of reconstructing model work.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        monkeypatch (pytest.MonkeyPatch): Scoped serializer failure.
        terminal (bool): Whether the operation was finish before serialization failed.
    """
    token = owner(harness)
    post(harness, sensor(), 1, token)
    monkeypatch.setattr(ReplyReservation, "encode", Mock(side_effect=MemoryError("private value")))
    payload = finish() if terminal else event("heart_rate", time=1, heart_rate=61)
    reply = post(harness, payload, 2, token)
    assert reply.status_code == 500 and reply.json() == {"error": "session_failed"}
    assert harness.service._receipt is None and harness.service._session is None
    assert post(harness, payload, 2, token).status_code == 409
    assert harness.factory.runners[0].events == [start(), sensor(), payload]


@pytest.mark.parametrize("mode", ["", "owned-v2", "OWNED-V1", "owned-v1,owned-v1"])
def test_unknown_mode_is_rejected_before_runner_creation(harness: LossHarness, mode: str) -> None:
    """Require the exact advertised recovery mode rather than silently accepting a new variant.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        mode (str): Unsupported negotiation value.
    """
    reply = post(harness, start(), 0, mode=mode)
    assert reply.status_code == 400 and reply.json() == {"error": "invalid_recovery_mode"}
    assert not harness.factory.runners


@pytest.mark.parametrize("header", ["X-Response-Recovery", "X-Session-Token", "X-Event-Sequence",
                                   "Content-Type", "Content-Encoding", "Content-Length"])
def test_duplicate_recovery_headers_are_rejected_without_eviction(
    harness: LossHarness, header: str,
) -> None:
    """Refuse ambiguous identity and format headers before accessing a retained receipt.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        header (str): Header repeated with the same otherwise-valid value.
    """
    token = owner(harness)
    original = post(harness, sensor(), 1, token)
    body = json.dumps(sensor()).encode()
    values = {"X-Response-Recovery": RECOVERY_MODE, "X-Session-Token": token,
              "X-Event-Sequence": "1", "Content-Type": "application/json",
              "Content-Encoding": "identity", "Content-Length": str(len(body))}
    headers = [*values.items(), (header, values[header])]
    reply = harness.relay.server.post("/v1/events", content=body, headers=headers)
    assert reply.status_code == 400
    assert post(harness, sensor(), 1, token).content == original.content


@pytest.mark.parametrize("length,status", [(4096, 200), (4097, 413)])
def test_recovery_request_byte_boundary_precedes_acceptance(
    harness: LossHarness, length: int, status: int,
) -> None:
    """Apply the exact receipt request cap without mutating on a one-byte overflow.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        length (int): Exact identity-encoded body size after valid JSON whitespace padding.
        status (int): Expected acceptance or pre-mutation rejection.
    """
    token = owner(harness)
    body = json.dumps(sensor()).encode()
    body += b" " * (length - len(body))
    reply = post(harness, sensor(), 1, token, body)
    assert reply.status_code == status
    assert len(harness.factory.runners[0].events) == (2 if status == 200 else 1)


@pytest.mark.parametrize("body", [b'{"type":"heart_rate","type":"finish"}', b'[]', b'\xff',
                                 b'{"heart_rate":NaN}', b'{'])
def test_invalid_recovery_json_cannot_retrieve_or_evict_saved_reply(
    harness: LossHarness, body: bytes,
) -> None:
    """Enforce strict bounded decoding before any receipt lookup or runner mutation.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        body (bytes): Invalid, duplicate-key, or unsupported JSON body.
    """
    token = owner(harness)
    original = post(harness, sensor(), 1, token)
    assert post(harness, sensor(), 1, token, body).status_code == 422
    assert post(harness, sensor(), 1, token).content == original.content


def test_query_cannot_alias_the_fixed_recovery_route(harness: LossHarness) -> None:
    """Keep recovery request identity limited to the exact fixed event route.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
    """
    reply = harness.relay.server.post(
        "/v1/events?extra=value", json=start(),
        headers={"X-Event-Sequence": "0", "X-Response-Recovery": RECOVERY_MODE},
    )
    assert reply.status_code == 400 and not harness.factory.runners


def test_safe_runner_rejection_preserves_the_previous_receipt(
    harness: LossHarness, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain an acknowledged result when the next operation rejects before changing runner state.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        monkeypatch (pytest.MonkeyPatch): Scoped safe runner rejection.
    """
    token = owner(harness)
    original = post(harness, sensor(), 1, token)
    runner = harness.factory.runners[0]
    monkeypatch.setattr(runner, "handle", Mock(side_effect=ValueError("private value")))
    reply = post(harness, finish(), 2, token)
    assert reply.status_code == 422 and reply.json() == {"error": "event_rejected"}
    assert post(harness, sensor(), 1, token).content == original.content


def test_terminal_runner_failure_invalidates_saved_evidence(
    harness: LossHarness, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clear the session and old receipt after an inference failure with partial runner progress.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        monkeypatch (pytest.MonkeyPatch): Scoped terminal runner failure.
    """
    token = owner(harness)
    post(harness, sensor(), 1, token)
    runner = harness.factory.runners[0]
    runner.phase = "failed"
    monkeypatch.setattr(runner, "handle", Mock(side_effect=ValueError("private value")))
    reply = post(harness, finish(), 2, token)
    assert reply.status_code == 500 and reply.json() == {"error": "session_failed"}
    assert harness.service._receipt is None
    assert post(harness, sensor(), 1, token).status_code == 409


def test_direct_python_request_cannot_supply_different_or_invalid_json(
    harness: LossHarness,
) -> None:
    """Bind internal callers to the same bytes and types used by the HTTP request identity.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
    """
    token = owner(harness)
    for body in (json.dumps(finish()).encode(), b'{"schema_version":"1.0.0",'
                 b'"type":"heart_rate","time":0,"heart_rate":true}'):
        with pytest.raises(ServiceError) as caught:
            harness.service.submit_recoverable(sensor(), token, 1, body)
        assert caught.value.status_code == 422
    assert harness.factory.runners[0].events == [start()]


class PausedFinish:
    """Pause one real session mutation so concurrent HTTP ordering can be tested."""

    def __init__(self, handle: Callable[[dict[str, Any]], list[dict[str, Any]]]) -> None:
        """Bind the original recording runner operation and explicit release controls.

        Args:
            handle (Callable[[dict[str, Any]], list[dict[str, Any]]]): Original runner method.
        """
        self.handle = handle
        self.entered, self.release = threading.Event(), threading.Event()


    def __call__(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        """Hold the mutation lock until the test permits finish to commit.

        Args:
            payload (dict[str, Any]): Finish operation selected by the test.
        """
        self.entered.set()
        assert self.release.wait(timeout=10), "Concurrent test did not release finish"
        return self.handle(payload)


def test_finish_commit_and_new_start_are_serialized_without_receipt_races(
    harness: LossHarness, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return busy during finish, then publish its receipt before a fresh start can invalidate it.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        monkeypatch (pytest.MonkeyPatch): Scoped runner pause under the service lock.
    """
    token = owner(harness)
    post(harness, sensor(), 1, token)
    runner = harness.factory.runners[0]
    pause = PausedFinish(runner.handle)
    monkeypatch.setattr(runner, "handle", pause)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(post, harness, finish(), 2, token)
        try:
            assert pause.entered.wait(timeout=10)
            assert post(harness, start(), 0).json() == {"error": "session_busy"}
            assert post(harness, sensor(), 1, token).json() == {"error": "session_busy"}
            assert harness.cancel(2, token) == (409, {"error": "session_busy"})
            assert harness.service.readiness()["ready"]
        finally:
            pause.release.set()
        completed = pending.result(timeout=10)
    assert completed.status_code == 200
    replay = post(harness, finish(), 2, token)
    assert replay.content == completed.content and replay.headers["X-Response-Replayed"] == "true"
    owner(harness)
    assert post(harness, finish(), 2, token).status_code == 403
    assert runner.events == [start(), sensor(), finish()]


@pytest.mark.parametrize("limit", [512, 8192])
def test_receipt_body_cap_respects_both_operator_limit_and_fixed_limit(
    harness: LossHarness, limit: int,
) -> None:
    """Use the smaller request bound without imposing recovery limits on legacy traffic.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        limit (int): Operator body limit below or above the fixed recovery limit.
    """
    controller = harness.relay.server.app.state.session_controller
    controller.config = replace(controller.config, max_line_bytes=limit)
    harness.service._settings = replace(harness.service._settings, max_line_bytes=limit)
    body = json.dumps(start()).encode()
    size = min(limit, 4096) + 1
    padded = body + b" " * (size - len(body))
    assert post(harness, start(), 0, body=padded).status_code == 413
    assert not harness.factory.runners
    if limit > 4096:
        assert post(harness, start(), 0, body=padded, mode=None).status_code == 200


def test_chunked_recovery_body_cannot_bypass_the_fixed_cap(harness: LossHarness) -> None:
    """Reject streamed overflow without trusting Content-Length or mutating the runner.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
    """
    token = owner(harness)
    body = json.dumps(sensor()).encode()
    reply = harness.relay.server.post(
        "/v1/events", content=iter([body, b" " * 4097]),
        headers={"Content-Type": "application/json", "X-Response-Recovery": RECOVERY_MODE,
                 "X-Session-Token": token, "X-Event-Sequence": "1"},
    )
    assert reply.status_code == 413 and harness.factory.runners[0].events == [start()]


def test_replay_does_not_consume_the_session_event_budget(harness: LossHarness) -> None:
    """Keep exact recovery available after the accepted-event budget is exhausted.

    Args:
        harness (LossHarness): Isolated real HTTP composition with a two-event budget.
    """
    harness.service._settings = replace(harness.service._settings, max_session_events=2)
    token = owner(harness)
    first = post(harness, sensor(), 1, token)
    assert post(harness, sensor(), 1, token).content == first.content
    assert post(harness, sensor(), 1, token).headers["X-Response-Replayed"] == "true"
    assert post(harness, sensor(), 2, token).json() == {"error": "session_event_limit"}
    assert post(harness, finish(), 2, token).status_code == 200
    assert harness.factory.runners[0].events == [start(), sensor(), finish()]


@pytest.mark.parametrize("point", ["after_acceptance", "during_body"])
def test_loss_of_replayed_reply_keeps_original_receipt_without_runner_work(
    harness: LossHarness, point: str,
) -> None:
    """Keep server recovery stable even when delivery of its replayed reply also fails.

    Args:
        harness (LossHarness): Isolated real HTTP composition and one-shot fault relay.
        point (str): Accepted-response loss boundary during an explicit manual replay.
    """
    token = owner(harness)
    original = post(harness, sensor(), 1, token)
    headers = {"Content-Type": "application/json", "X-Response-Recovery": RECOVERY_MODE,
               "X-Session-Token": token, "X-Event-Sequence": "1"}
    harness.relay.arm(point)
    with pytest.raises(HTTPReplayError):
        harness.transport.request("POST", "/v1/events", sensor(), headers)
    assert harness.relay.attempts == 1
    recovered = post(harness, sensor(), 1, token)
    assert recovered.content == original.content
    assert recovered.headers["X-Response-Replayed"] == "true"
    assert harness.factory.runners[0].events == [start(), sensor()]


@pytest.mark.parametrize("mode", [None, RECOVERY_MODE])
def test_failed_fresh_start_invalidates_the_preceding_terminal_receipt(
    harness: LossHarness, monkeypatch: pytest.MonkeyPatch, mode: str | None,
) -> None:
    """Clear stale completion evidence after a new runner fails during construction.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        monkeypatch (pytest.MonkeyPatch): Scoped terminal startup failure.
        mode (str | None): New owner's negotiated or legacy request mode.
    """
    token = owner(harness)
    post(harness, finish(), 1, token)
    monkeypatch.setattr(service_sessions, "RawSessionRunner",
                        Mock(side_effect=RuntimeError("private startup value")))
    failed = post(harness, start(), 0, mode=mode)
    assert failed.status_code == 500 and failed.json() == {"error": "session_failed"}
    assert harness.service._receipt is None
    assert post(harness, finish(), 1, token).status_code == 409
