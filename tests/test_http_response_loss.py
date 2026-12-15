from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx2 as httpx
import pytest
from fastapi.testclient import TestClient
from http_response_loss_support import (
    FaultPoint,
    LossHarness,
    ResponseLossRelay,
    RunnerFactory,
    VirtualClock,
    event,
    finish,
    sensor,
    start,
)

from sleep_classifier import service_sessions
from sleep_classifier.bundle_runtime import RuntimeIdentity
from sleep_classifier.http_service import create_app
from sleep_classifier.http_transport import BoundedJSONTransport, HTTPReplayError
from sleep_classifier.service_config import ServiceConfig
from sleep_classifier.service_sessions import SessionService


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> Iterator[LossHarness]:
    """Compose real routes and session state with a fake runner and in-memory HTTP relay.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped seams and forbidden external operations.
    """
    factory, clock = RunnerFactory(), VirtualClock()
    monkeypatch.setattr(service_sessions, "RawSessionRunner", factory)
    monkeypatch.setattr(service_sessions.StreamingEpochPredictor, "_resolve_device", Mock())
    monkeypatch.setattr(
        RuntimeIdentity, "verify", Mock(side_effect=AssertionError("no runtime load")),
    )
    monkeypatch.setattr("torch.load", Mock(side_effect=AssertionError("no model load")))
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", Mock(side_effect=AssertionError("no network")),
    )
    settings = ServiceConfig(bundle_dir=Path("synthetic-not-read"), idle_timeout_seconds=10,
                             max_session_events=8)
    inert_bundle = SimpleNamespace(manifest={"runtime": {"validated_device": "cpu"}})
    service = SessionService(settings, bundle_factory=Mock(return_value=inert_bundle), clock=clock)
    with TestClient(create_app(service=service)) as server:
        relay = ResponseLossRelay(server)
        with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(relay),
                          trust_env=False, follow_redirects=False) as client:
            yield LossHarness(service, clock, factory, relay, BoundedJSONTransport(client, 4096))


def test_healthy_delivery_control_preserves_real_sequence_and_completion(
    harness: LossHarness,
) -> None:
    """Prove the relay delivers normal replies and drives the real session implementation.

    Args:
        harness (LossHarness): Isolated real HTTP composition with no model or network.
    """
    status, opened = harness.submit(start(), 0)
    assert status == 200 and opened["next_sequence"] == 1
    token = opened["session_token"]
    assert harness.submit(sensor(), 1, token)[1]["next_sequence"] == 2
    status, closed = harness.submit(finish(), 2, token)
    assert status == 200 and closed["records"] == [{"type": "session_finished"}]
    assert harness.factory.runners[0].events == [start(), sensor(), finish()]
    assert harness.relay.attempts == harness.relay.dispatches == 3
    assert harness.relay.statuses == [200, 200, 200]


@pytest.mark.parametrize("owned", [False, True])
def test_loss_before_dispatch_does_not_mutate_or_retry(harness: LossHarness, owned: bool) -> None:
    """Distinguish a proven nondispatch control from an ambiguous accepted-reply loss.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        owned (bool): Whether the request advances an acknowledged existing owner.
    """
    token = harness.submit(start(), 0)[1]["session_token"] if owned else None
    payload, sequence = (sensor(), 1) if owned else (start(), 0)
    previous_attempts, previous_dispatches = harness.relay.attempts, harness.relay.dispatches
    harness.relay.arm("before_dispatch")
    with pytest.raises(HTTPReplayError, match="http_transport_failed"):
        harness.submit(payload, sequence, token)
    assert harness.relay.attempts == previous_attempts + 1
    assert harness.relay.dispatches == previous_dispatches
    assert len(harness.factory.runners) == int(owned)
    if owned:
        assert harness.factory.runners[0].events == [start()]
    # This explicit test action is not client retry behavior
    status, reply = harness.submit(payload, sequence, token)
    assert status == 200 and reply["next_sequence"] == sequence + 1


@pytest.mark.parametrize("point", ["after_acceptance", "during_body"])
def test_lost_start_leaves_no_client_owner_and_requires_expiry(
    harness: LossHarness, point: FaultPoint,
) -> None:
    """Expose the lost-start-token gap without obtaining the token from server state.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        point (FaultPoint): Accepted reply loss before headers or during body delivery.
    """
    harness.relay.arm(point)
    with pytest.raises(HTTPReplayError, match="http_transport_failed"):
        harness.submit(start(), 0)
    assert harness.relay.statuses == [200]
    assert harness.relay.attempts == harness.relay.dispatches == 1
    assert harness.factory.runners[0].events == [start()]
    assert harness.submit(start(), 0) == (409, {"error": "session_active"})
    assert harness.cancel(1, "not-the-owner") == (403, {"error": "invalid_owner"})
    harness.clock.now = 10
    assert harness.transport.request("GET", "/readyz") == (200, {"ready": True, "reason": None})
    assert harness.submit(start(), 0)[0] == 200
    assert len(harness.factory.runners) == 2
    assert all(runner.events == [start()] for runner in harness.factory.runners)


@pytest.mark.parametrize("point", ["after_acceptance", "during_body"])
@pytest.mark.parametrize("kind", ["heart_rate", "watermark"])
def test_lost_owned_reply_advances_once_but_cannot_be_recovered_today(
    harness: LossHarness, point: FaultPoint, kind: str,
) -> None:
    """Show exact duplicate rejection without reapplying an accepted owned event.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        point (FaultPoint): Accepted reply loss before headers or during body delivery.
        kind (str): Sensor or watermark operation whose reply is lost.
    """
    token = harness.submit(start(), 0)[1]["session_token"]
    payload = sensor() if kind == "heart_rate" else event("watermark", sensor="heart_rate", time=0)
    harness.relay.arm(point)
    with pytest.raises(HTTPReplayError, match="http_transport_failed"):
        harness.submit(payload, 1, token)
    assert harness.relay.statuses == [200, 200]
    assert harness.relay.attempts == 2
    assert harness.factory.runners[0].events == [start(), payload]
    assert harness.submit(payload, 1, token) == (409, {"error": "sequence_conflict"})
    assert harness.factory.runners[0].events == [start(), payload]
    assert harness.cancel(1, token) == (409, {"error": "sequence_conflict"})
    # Only the test observer knows acceptance occurred; a real client must not guess two
    assert harness.cancel(2, token) == (200, {"status": "cancelled"})


@pytest.mark.parametrize("point", ["after_acceptance", "during_body"])
def test_lost_finish_reply_loses_completion_evidence_without_reexecution(
    harness: LossHarness, point: FaultPoint,
) -> None:
    """Keep a released session distinct from an acknowledged terminal integrity record.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        point (FaultPoint): Accepted terminal reply loss boundary.
    """
    token = harness.submit(start(), 0)[1]["session_token"]
    harness.relay.arm(point)
    with pytest.raises(HTTPReplayError, match="http_transport_failed"):
        harness.submit(finish(), 1, token)
    assert harness.relay.attempts == 2 and harness.relay.statuses == [200, 200]
    assert harness.factory.runners[0].phase == "finished"
    assert harness.submit(finish(), 1, token) == (409, {"error": "no_active_session"})
    assert harness.cancel(1, token) == (409, {"error": "no_active_session"})
    assert harness.factory.runners[0].events == [start(), finish()]
    assert harness.submit(start(), 0)[0] == 200


@pytest.mark.parametrize("point", ["before_dispatch", "after_acceptance", "during_body"])
def test_lost_cancellation_has_distinct_server_outcomes_and_no_automatic_cleanup(
    harness: LossHarness, point: FaultPoint,
) -> None:
    """Expose cancellation ambiguity without claiming completion or sending hidden cleanup.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
        point (FaultPoint): Boundary where the explicit cancellation exchange is interrupted.
    """
    token = harness.submit(start(), 0)[1]["session_token"]
    harness.relay.arm(point)
    with pytest.raises(HTTPReplayError, match="http_transport_failed"):
        harness.cancel(1, token)
    assert harness.relay.attempts == 2
    assert harness.factory.runners[0].events == [start()]
    if point == "before_dispatch":
        assert harness.relay.statuses == [200]
        assert harness.submit(start(), 0) == (409, {"error": "session_active"})
        assert harness.cancel(1, token) == (200, {"status": "cancelled"})
    else:
        assert harness.relay.statuses == [200, 200]
        assert harness.cancel(1, token) == (409, {"error": "no_active_session"})
    assert harness.submit(start(), 0)[0] == 200


def test_repeated_owned_request_does_not_refresh_idle_after_reply_loss(
    harness: LossHarness,
) -> None:
    """Prove rejected duplicate attempts cannot keep an ambiguous session alive.

    Args:
        harness (LossHarness): Isolated real HTTP composition with virtual service time.
    """
    token = harness.submit(start(), 0)[1]["session_token"]
    harness.clock.now = 1
    harness.relay.arm("after_acceptance")
    with pytest.raises(HTTPReplayError):
        harness.submit(sensor(), 1, token)
    harness.clock.now = 5
    assert harness.submit(sensor(), 1, token) == (409, {"error": "sequence_conflict"})
    harness.clock.now = 11
    assert harness.submit(sensor(), 1, token) == (409, {"error": "no_active_session"})
    assert harness.factory.runners[0].events == [start(), sensor()]


def test_wrong_owner_cannot_use_ambiguous_request_as_progress_or_ownership_probe(
    harness: LossHarness,
) -> None:
    """Preserve ownership checks and the accepted-event count after a lost reply.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
    """
    token = harness.submit(start(), 0)[1]["session_token"]
    harness.relay.arm("after_acceptance")
    with pytest.raises(HTTPReplayError):
        harness.submit(sensor(), 1, token)
    assert harness.submit(sensor(), 1, "wrong-owner") == (403, {"error": "invalid_owner"})
    assert harness.submit(sensor(), 2, "wrong-owner") == (403, {"error": "invalid_owner"})
    assert harness.factory.runners[0].events == [start(), sensor()]


def test_restart_discards_ambiguous_session_and_prevents_old_owner_reuse(
    harness: LossHarness,
) -> None:
    """Record the process-local recovery boundary without treating a restart as durable recovery.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
    """
    token = harness.submit(start(), 0)[1]["session_token"]
    harness.relay.arm("after_acceptance")
    with pytest.raises(HTTPReplayError):
        harness.submit(sensor(), 1, token)
    harness.service.close()
    harness.service.load()
    assert harness.submit(sensor(), 1, token) == (409, {"error": "no_active_session"})
    replacement = harness.submit(start(), 0)[1]["session_token"]
    assert replacement != token
    assert harness.submit(sensor(), 1, token) == (403, {"error": "invalid_owner"})
    assert harness.factory.runners[0].events == [start(), sensor()]


def test_partial_reply_is_closed_without_returning_a_success_or_private_exception(
    harness: LossHarness,
) -> None:
    """Check real bounded-stream cleanup and sanitized failure text after accepted bytes arrive.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
    """
    token = harness.submit(start(), 0)[1]["session_token"]
    harness.relay.arm("during_body")
    with pytest.raises(HTTPReplayError) as caught:
        harness.submit(sensor(), 1, token)
    assert str(caught.value) == "http_transport_failed"
    assert token not in str(caught.value)
    assert caught.value.__suppress_context__
    assert harness.relay.interrupted is not None
    assert harness.relay.interrupted.closed and harness.relay.interrupted.chunks_read == 1
    assert harness.relay.attempts == 2 and harness.relay.statuses == [200, 200]


def test_changed_body_cannot_replace_the_event_whose_reply_was_lost(harness: LossHarness) -> None:
    """Keep the old sequence immutable even when a caller changes its request body.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
    """
    token = harness.submit(start(), 0)[1]["session_token"]
    harness.relay.arm("after_acceptance")
    with pytest.raises(HTTPReplayError):
        harness.submit(sensor(), 1, token)
    changed = event("heart_rate", time=0, heart_rate=90)
    assert harness.submit(changed, 1, token) == (409, {"error": "sequence_conflict"})
    assert harness.factory.runners[0].events == [start(), sensor()]


def test_lost_finish_owner_cannot_reach_a_replacement_session(harness: LossHarness) -> None:
    """Keep a released generation separate from a fresh owner after terminal response loss.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
    """
    token = harness.submit(start(), 0)[1]["session_token"]
    harness.relay.arm("after_acceptance")
    with pytest.raises(HTTPReplayError):
        harness.submit(finish(), 1, token)
    replacement = harness.submit(start(), 0)[1]["session_token"]
    assert replacement != token
    assert harness.submit(finish(), 1, token) == (403, {"error": "invalid_owner"})
    assert harness.factory.runners[1].events == [start()]


def test_fault_requires_real_acceptance_and_cannot_turn_a_rejection_into_loss(
    harness: LossHarness,
) -> None:
    """Reject a broken test setup that injects accepted-response loss on a failed request.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
    """
    harness.submit(start(), 0)
    harness.relay.arm("after_acceptance")
    with pytest.raises(AssertionError, match="requires successful acceptance"):
        harness.submit(start(), 0)
    assert harness.relay.statuses == [200, 409]
    assert len(harness.factory.runners) == 1


def test_one_shot_fault_cannot_be_silently_overwritten(harness: LossHarness) -> None:
    """Keep the chosen loss boundary explicit until one request consumes it.

    Args:
        harness (LossHarness): Isolated real HTTP composition.
    """
    harness.relay.arm("before_dispatch")
    with pytest.raises(ValueError, match="already armed"):
        harness.relay.arm("after_acceptance")
    with pytest.raises(HTTPReplayError):
        harness.submit(start(), 0)
    assert harness.submit(start(), 0)[0] == 200
