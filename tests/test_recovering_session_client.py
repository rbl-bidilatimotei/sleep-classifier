import math
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import Mock

import httpx2 as httpx
import pytest
from client_recovery_support import TOKEN, RecoveryPeer, manifest, plan

from sleep_classifier.bundle_runtime import RuntimeIdentity
from sleep_classifier.http_transport import HTTPReplayError
from sleep_classifier.recovering_session_client import RecoveringSessionClient


@pytest.fixture(autouse=True)
def forbid_external_operations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forbid network requests, runtime verification, and model restoration in client tests.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped guards around forbidden external operations.
    """
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", Mock(side_effect=AssertionError("network")),
    )
    monkeypatch.setattr(RuntimeIdentity, "verify", Mock(side_effect=AssertionError("runtime")))
    monkeypatch.setattr("torch.load", Mock(side_effect=AssertionError("model")))


@pytest.fixture
def peer() -> RecoveryPeer:
    """Create a fresh synthetic peer with no shared ownership or failure state."""
    return RecoveryPeer()


@pytest.fixture
def client(peer: RecoveryPeer) -> Iterator[RecoveringSessionClient]:
    """Own one isolated generation and always release its local HTTP resources.

    Args:
        peer (RecoveryPeer): Deterministic peer and monotonic deadline clock.
    """
    with RecoveringSessionClient("http://testserver", manifest(), plan(),
                                 max_response_bytes=1024, transport=httpx.MockTransport(peer),
                                 clock=peer.clock) as session:
        yield session


def assert_stopped(client: RecoveringSessionClient, peer: RecoveryPeer, sequence: int) -> None:
    """Prove that a failed generation cannot resume requests or send speculative cleanup.

    Args:
        client (RecoveringSessionClient): Generation with an unresolved or invalid reply.
        peer (RecoveryPeer): In-memory request evidence.
        sequence (int): Event ordinal selected for an attempted resume.
    """
    count = len(peer.requests)
    with pytest.raises(HTTPReplayError, match="client_not_active"):
        client.submit(sequence)
    with pytest.raises(HTTPReplayError, match="client_not_active"):
        client.cancel()
    assert len(peer.requests) == count
    assert client._validator is None and not client._bodies


def test_healthy_generation_releases_each_confirmed_sequence_once(
    client: RecoveringSessionClient, peer: RecoveryPeer,
) -> None:
    """Deduplicate repeated local calls without retaining a history of returned records.

    Args:
        client (RecoveringSessionClient): Isolated client generation.
        peer (RecoveryPeer): Synthetic peer request evidence.
    """
    records = []
    for sequence in range(client.event_count):
        records.extend(client.submit(sequence))
        assert client.submit(sequence) == []
    assert [record["type"] for record in records] == ["session_started", "session_finished"]
    assert client.completed and client.accepted_events == 3 and client.retry_count == 0
    assert len(peer.requests) == 3
    assert client._validator is None and not client._events and not client._bodies
    assert all("cookie" not in request.headers for request in peer.requests)


@pytest.mark.parametrize("sequence", [1, 2])
@pytest.mark.parametrize("fault", ["before", "after", "partial", "invalid_json"])
def test_ambiguous_owned_failure_has_one_exact_retry_and_one_commit(
    client: RecoveringSessionClient, peer: RecoveryPeer, sequence: int, fault: str,
) -> None:
    """Reuse serialized bytes and headers while applying a recovered event only once.

    Args:
        client (RecoveringSessionClient): Isolated client generation.
        peer (RecoveryPeer): Synthetic peer with a chosen original delivery fault.
        sequence (int): Owned sensor or terminal operation.
        fault (str): Nondispatch, accepted loss, stream loss, or JSON decoding fault.
    """
    for ordinal in range(sequence):
        client.submit(ordinal)
    peer.faults[("POST", sequence, 1)] = fault
    records = client.submit(sequence)
    original, retry = peer.requests[-2:]
    assert original.content == retry.content
    assert list(original.headers.raw) == list(retry.headers.raw)
    assert original.url == retry.url and "cookie" not in retry.headers
    assert client.accepted_events == sequence + 1 and client.retry_count == 1
    assert peer.attempts[("POST", sequence)] == 2
    assert client.submit(sequence) == []
    assert [record["type"] for record in records] == (["session_finished"] if sequence == 2 else [])
    assert all(stream.closed for stream in peer.streams)


@pytest.mark.parametrize("first,second", [("after", "after"), ("partial", "partial"),
                                        ("invalid_json", "invalid_json"), ("before", "after")])
def test_second_failure_stops_without_a_third_send(
    client: RecoveringSessionClient, peer: RecoveryPeer, first: str, second: str,
) -> None:
    """Keep the retry count hard when both original and recovery deliveries fail.

    Args:
        client (RecoveringSessionClient): Isolated client generation.
        peer (RecoveryPeer): Controlled two-attempt failure peer.
        first (str): Original request failure.
        second (str): Recovery request failure.
    """
    client.submit(0)
    peer.faults[("POST", 1, 1)] = first
    peer.faults[("POST", 1, 2)] = second
    with pytest.raises(HTTPReplayError):
        client.submit(1)
    assert peer.attempts[("POST", 1)] == 2 and client.retry_count == 1
    assert client.accepted_events == 1
    assert_stopped(client, peer, 1)


@pytest.mark.parametrize("fault", ["before", "after", "partial", "invalid_json", "missing_mode",
                                  "wrong_mode", "duplicate_mode", "missing_flag", "first_replayed"])
def test_unacknowledged_start_never_retries_or_reveals_an_owner(
    client: RecoveringSessionClient, peer: RecoveryPeer, fault: str,
) -> None:
    """Reject older or invalid start acknowledgements without enabling recovery.

    Args:
        client (RecoveringSessionClient): Isolated new generation.
        peer (RecoveryPeer): Synthetic peer with lost or invalid start reply.
        fault (str): Startup delivery or negotiation failure.
    """
    peer.faults[("POST", 0, 1)] = fault
    with pytest.raises(HTTPReplayError) as caught:
        client.submit(0)
    assert TOKEN not in str(caught.value)
    assert client.retry_count == 0 and client.accepted_events == 0
    assert len(peer.requests) == 1
    assert_stopped(client, peer, 0)


@pytest.mark.parametrize("status", [400, 403, 409, 422, 429, 500, 503])
@pytest.mark.parametrize("body", ["valid", "invalid", "partial"])
def test_explicit_error_status_never_retries_even_with_unreadable_body(
    client: RecoveringSessionClient, peer: RecoveryPeer, status: int, body: str,
) -> None:
    """Respect an observed rejection before considering transport or JSON recovery.

    Args:
        client (RecoveringSessionClient): Isolated negotiated generation.
        peer (RecoveryPeer): Peer returning a selected explicit error.
        status (int): Observed server error status.
        body (str): Complete, malformed, or interrupted error body.
    """
    client.submit(0)
    peer.faults[("POST", 1, 1)] = f"status_{status}_{body}"
    with pytest.raises(HTTPReplayError, match=f"http_status_{status}"):
        client.submit(1)
    assert peer.attempts[("POST", 1)] == 1 and client.retry_count == 0
    assert_stopped(client, peer, 1)


@pytest.mark.parametrize("fault", ["wrong_token", "wrong_sequence", "invalid_record",
                                  "wrong_bundle",
                                  "missing_mode", "wrong_mode", "duplicate_mode", "wide_mode",
                                  "missing_flag", "wrong_flag", "first_replayed", "redirect",
                                  "wrong_media", "encoding", "oversize", "unexpected"])
def test_protocol_and_security_failures_stop_without_retry(
    client: RecoveringSessionClient, peer: RecoveryPeer, fault: str,
) -> None:
    """Do not reinterpret invalid identity, metadata, formats, or resource bounds as delivery loss.

    Args:
        client (RecoveringSessionClient): Isolated negotiated generation.
        peer (RecoveryPeer): Peer with a complete but unacceptable response.
        fault (str): Selected semantic, format, or unexpected failure.
    """
    client.submit(0)
    peer.faults[("POST", 1, 1)] = fault
    with pytest.raises(HTTPReplayError) as caught:
        client.submit(1)
    assert TOKEN not in str(caught.value)
    assert client.accepted_events == 1 and client.retry_count == 0
    assert peer.attempts[("POST", 1)] == 1
    assert_stopped(client, peer, 1)


def test_deadline_is_not_reset_after_failure(
    client: RecoveringSessionClient, peer: RecoveryPeer,
) -> None:
    """Refuse the sole retry at exact deadline equality without counting a nonexistent request.

    Args:
        client (RecoveringSessionClient): Isolated negotiated generation.
        peer (RecoveryPeer): Controlled clock advancing through the original delivery window.
    """
    client.submit(0)
    peer.faults[("POST", 1, 1)] = "late_failure"
    with pytest.raises(HTTPReplayError, match="client_deadline_exceeded"):
        client.submit(1)
    assert peer.attempts[("POST", 1)] == 1 and client.retry_count == 0
    assert_stopped(client, peer, 1)


def test_retry_timeout_uses_only_original_remaining_window(
    client: RecoveringSessionClient, peer: RecoveryPeer,
) -> None:
    """Clamp the recovery socket timeout instead of granting a new thirty-second lifetime.

    Args:
        client (RecoveringSessionClient): Isolated negotiated generation.
        peer (RecoveryPeer): Controlled peer consuming twenty-nine original seconds.
    """
    client.submit(0)
    peer.faults[("POST", 1, 1)] = "slow_failure"
    client.submit(1)
    assert peer.requests[-1].extensions["timeout"]["read"] == pytest.approx(1.0)
    assert peer.requests[-1].extensions["timeout"]["connect"] == pytest.approx(1.0)


def test_late_valid_reply_is_not_committed(
    client: RecoveringSessionClient, peer: RecoveryPeer,
) -> None:
    """Stop when a complete successful reply arrives after the fixed client deadline.

    Args:
        client (RecoveringSessionClient): Isolated negotiated generation.
        peer (RecoveryPeer): Peer delivering its response at exact expiry.
    """
    client.submit(0)
    peer.faults[("POST", 1, 1)] = "late_success"
    with pytest.raises(HTTPReplayError, match="client_deadline_exceeded"):
        client.submit(1)
    assert client.accepted_events == 1 and client.retry_count == 0
    assert_stopped(client, peer, 1)


@pytest.mark.parametrize("fault", ["before", "after", "partial", "invalid_json"])
def test_cancellation_has_one_attempt_and_no_completion_claim(
    client: RecoveringSessionClient, peer: RecoveryPeer, fault: str,
) -> None:
    """Keep explicit cancellation outside response recovery even with an acknowledged owner.

    Args:
        client (RecoveringSessionClient): Isolated negotiated generation.
        peer (RecoveryPeer): Peer interrupting the cancellation exchange.
        fault (str): Cancellation delivery or decoding failure.
    """
    client.submit(0)
    peer.faults[("DELETE", 1, 1)] = fault
    with pytest.raises(HTTPReplayError):
        client.cancel()
    assert peer.attempts[("DELETE", 1)] == 1 and client.retry_count == 0
    assert not client.completed
    assert_stopped(client, peer, 1)


def test_explicit_cancellation_uses_only_acknowledged_sequence(
    client: RecoveringSessionClient, peer: RecoveryPeer,
) -> None:
    """Release a known owner once without fabricating a terminal integrity record.

    Args:
        client (RecoveringSessionClient): Isolated negotiated generation.
        peer (RecoveryPeer): Successful synthetic cancellation peer.
    """
    client.submit(0)
    client.submit(1)
    client.cancel()
    request = peer.requests[-1]
    assert request.method == "DELETE" and request.headers["X-Event-Sequence"] == "2"
    assert not request.content and not client.completed
    assert_stopped(client, peer, 2)


@pytest.mark.parametrize("sequence", [True, -1, 1, 3, 0.0])
def test_local_sequence_misuse_makes_no_request_and_keeps_generation_usable(
    client: RecoveringSessionClient, peer: RecoveryPeer, sequence: Any,
) -> None:
    """Reject local invalid ordinals without consuming or stopping an untouched generation.

    Args:
        client (RecoveringSessionClient): Isolated new generation.
        peer (RecoveryPeer): Synthetic peer with empty request evidence.
        sequence (Any): Invalid or premature input ordinal.
    """
    with pytest.raises(HTTPReplayError, match="client_sequence_invalid"):
        client.submit(sequence)
    assert not peer.requests
    assert client.submit(0)[0]["type"] == "session_started"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, True])
def test_invalid_or_regressing_clock_stops_before_next_send(
    client: RecoveringSessionClient, peer: RecoveryPeer, value: Any,
) -> None:
    """Do not extend recovery by accepting a malformed or backward deadline clock.

    Args:
        client (RecoveringSessionClient): Isolated negotiated generation.
        peer (RecoveryPeer): Controlled observer clock.
        value (Any): Unsupported or regressing clock value.
    """
    client.submit(0)
    peer.clock.now = value
    with pytest.raises(HTTPReplayError, match="client_clock_invalid"):
        client.submit(1)
    assert len(peer.requests) == 1
    assert_stopped(client, peer, 1)


def test_external_input_edits_cannot_change_frozen_wire_bytes(peer: RecoveryPeer) -> None:
    """Keep request identity stable when the caller edits its original input objects.

    Args:
        peer (RecoveryPeer): In-memory peer retaining exact request bytes.
    """
    events, expected = plan(), manifest()
    with RecoveringSessionClient("http://testserver", expected, events,
                                 transport=httpx.MockTransport(peer), clock=peer.clock) as session:
        events[1]["heart_rate"] = 99
        expected["bundle_id"] = "changed"
        session.submit(0)
        session.submit(1)
    assert b'"heart_rate": 60' in peer.requests[-1].content


def test_generations_with_reused_session_names_do_not_share_deduplication(
    peer: RecoveryPeer,
) -> None:
    """Require a new start acknowledgement even when participant names are reused.

    Args:
        peer (RecoveryPeer): First independent synthetic peer.
    """
    for instance in (peer, RecoveryPeer()):
        with RecoveringSessionClient("http://testserver", manifest(), plan(),
                                     transport=httpx.MockTransport(instance)) as session:
            assert session.submit(0)[0]["type"] == "session_started"
        assert len(instance.requests) == 1


@pytest.mark.parametrize("kwargs", [{"timeout_seconds": 0}, {"timeout_seconds": math.inf},
                                   {"timeout_seconds": True}, {"timeout_seconds": 31},
                                   {"max_response_bytes": 0}, {"max_response_bytes": True},
                                   {"max_response_bytes": 1048577}, {"clock": None}])
def test_invalid_client_limits_fail_without_network(
    peer: RecoveryPeer, kwargs: dict[str, Any],
) -> None:
    """Reject invalid finite bounds before a client can submit any operation.

    Args:
        peer (RecoveryPeer): Synthetic peer with empty request evidence.
        kwargs (dict[str, Any]): Unsupported constructor options.
    """
    with pytest.raises(ValueError):
        RecoveringSessionClient("http://testserver", manifest(), plan(),
                                transport=httpx.MockTransport(peer), **kwargs)
    assert not peer.requests


@pytest.mark.parametrize("source", [[], [dict(plan()[0], private=["large"] * 10000)],
                                    [dict(plan()[0], session_id="x" * 129)], plan() * 4000])
def test_invalid_or_unbounded_input_is_rejected_before_copying_or_sending(
    peer: RecoveryPeer, source: list[dict[str, Any]],
) -> None:
    """Keep invalid, nested, and oversized plans outside the client generation.

    Args:
        peer (RecoveryPeer): Synthetic peer with empty request evidence.
        source (list[dict[str, Any]]): Invalid or excessive source plan.
    """
    with pytest.raises(ValueError):
        RecoveringSessionClient("http://testserver", manifest(), source,
                                transport=httpx.MockTransport(peer))
    assert not peer.requests


def test_interrupt_during_owned_send_invalidates_the_generation(
    client: RecoveringSessionClient, peer: RecoveryPeer,
) -> None:
    """Prevent a caller from resuming an interrupted operation with an ambiguous outcome.

    Args:
        client (RecoveringSessionClient): Isolated negotiated generation.
        peer (RecoveryPeer): Peer raising a controlled KeyboardInterrupt.
    """
    client.submit(0)
    peer.faults[("POST", 1, 1)] = "interrupt"
    with pytest.raises(KeyboardInterrupt):
        client.submit(1)
    assert client.retry_count == 0
    assert_stopped(client, peer, 1)


class PausedPeer:
    """Hold one in-memory exchange while a second client operation is attempted."""

    def __init__(self, peer: RecoveryPeer) -> None:
        """Bind the peer and explicit pause boundaries.

        Args:
            peer (RecoveryPeer): Peer whose first owned operation will be delayed.
        """
        self.peer = peer
        self.entered, self.release = threading.Event(), threading.Event()


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Wait only for the chosen operation and then dispatch once.

        Args:
            request (httpx.Request): Outbound production-client request.
        """
        if request.headers["X-Event-Sequence"] == "1":
            self.entered.set()
            assert self.release.wait(timeout=10)
        return self.peer(request)


def test_client_allows_only_one_operation_in_flight(peer: RecoveryPeer) -> None:
    """Reject concurrent submits and cancellation without queuing a second mutation.

    Args:
        peer (RecoveryPeer): Deterministic in-memory peer.
    """
    pause = PausedPeer(peer)
    with RecoveringSessionClient("http://testserver", manifest(), plan(),
                                 transport=httpx.MockTransport(pause)) as session:
        session.submit(0)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(session.submit, 1)
            try:
                assert pause.entered.wait(timeout=10)
                with pytest.raises(HTTPReplayError, match="client_busy"):
                    session.submit(1)
                with pytest.raises(HTTPReplayError, match="client_busy"):
                    session.cancel()
            finally:
                pause.release.set()
            assert pending.result(timeout=10) == []
        assert len(peer.requests) == 2
        assert session.submit(1) == []


def test_deadline_stops_a_dribbling_body_before_full_consumption(
    client: RecoveringSessionClient, peer: RecoveryPeer,
) -> None:
    """Check time between response chunks instead of waiting for a slow body to finish.

    Args:
        client (RecoveringSessionClient): Isolated negotiated generation.
        peer (RecoveryPeer): Peer advancing virtual time for each streamed chunk.
    """
    client.submit(0)
    peer.faults[("POST", 1, 1)] = "slow_body"
    with pytest.raises(HTTPReplayError, match="client_deadline_exceeded"):
        client.submit(1)
    assert peer.streams[-1].consumed == 3 and peer.streams[-1].closed
    assert len(peer.requests) == 2 and client.retry_count == 0
    assert_stopped(client, peer, 1)
