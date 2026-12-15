from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

import httpx2 as httpx
from fastapi.testclient import TestClient

from sleep_classifier.http_transport import BoundedJSONTransport
from sleep_classifier.service_sessions import SessionService

FaultPoint = Literal["before_dispatch", "after_acceptance", "during_body"]


class VirtualClock:
    """Control idle boundaries without sleeping or reading system time."""

    def __init__(self) -> None:
        """Start the isolated monotonic clock at zero."""
        self.now = 0.0


    def __call__(self) -> float:
        """Return the controlled service time."""
        return self.now


class RecordingRunner:
    """Record service mutations without constructing a model or reading sensors."""

    def __init__(self) -> None:
        """Create empty accepted-event evidence and a new runner phase."""
        self.events: list[dict[str, Any]] = []
        self.phase = "new"


    def handle(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        """Record one accepted event and return deterministic protocol markers.

        Args:
            event (dict[str, Any]): Synthetic input already validated by the service.
        """
        self.events.append(dict(event))
        self.phase = "finished" if event["type"] == "finish" else "active"
        return [{"type": "session_finished"}] if self.phase == "finished" else []


    def status(self) -> dict[str, str]:
        """Return the runner phase without fabricating model integrity."""
        return {"phase": self.phase}


class RunnerFactory:
    """Retain isolated runner instances for mutation-count assertions."""

    def __init__(self) -> None:
        """Start without any runner or model state."""
        self.runners: list[RecordingRunner] = []


    def __call__(self, bundle: Any, **limits: int) -> RecordingRunner:
        """Replace only the service's runner construction in synthetic tests.

        Args:
            bundle (Any): Inert bundle substitute supplied by the test fixture.
            **limits (int): Service resource limits unused by this recording fake.
        """
        runner = RecordingRunner()
        self.runners.append(runner)
        return runner


class InterruptedBody(httpx.SyncByteStream):
    """Deliver a partial accepted reply before simulating a connection loss."""

    def __init__(self, body: bytes) -> None:
        """Keep only a prefix which cannot contain a complete reply.

        Args:
            body (bytes): Real HTTP response bytes produced before the injected loss.
        """
        self.prefix = body[:1]
        self.closed = False
        self.chunks_read = 0


    def __iter__(self) -> Iterator[bytes]:
        """Yield the prefix once and fail while the client reads the remainder."""
        self.chunks_read += 1
        yield self.prefix
        raise httpx.ReadError("synthetic response interrupted")


    def close(self) -> None:
        """Record resource release after the bounded decoder rejects the reply."""
        self.closed = True


class ResponseLossRelay:
    """Bridge a mock HTTP client to real in-process routes with one armed fault."""

    def __init__(self, server: TestClient) -> None:
        """Bind the in-process server without sockets, retries, or saved credentials.

        Args:
            server (TestClient): Running real application with an injected recording runner.
        """
        self.server = server
        self.fault: FaultPoint | None = None
        self.attempts = 0
        self.dispatches = 0
        self.statuses: list[int] = []
        self.interrupted: InterruptedBody | None = None


    def arm(self, point: FaultPoint) -> None:
        """Select exactly one fault for the next request.

        Args:
            point (FaultPoint): Controlled boundary before dispatch or after successful acceptance.
        """
        if self.fault is not None:
            raise ValueError("A fault is already armed")
        self.fault = point


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Forward once or interrupt at the selected boundary without replaying requests.

        Args:
            request (httpx.Request): Request from the production bounded JSON transport.
        """
        self.attempts += 1
        fault, self.fault = self.fault, None
        if fault == "before_dispatch":
            raise httpx.ConnectError("synthetic request not dispatched", request=request)

        self.dispatches += 1
        response = self.server.request(
            request.method, request.url.path, content=request.content,
            headers=dict(request.headers),
        )
        self.statuses.append(response.status_code)
        if fault is not None:
            assert response.status_code == 200, "The selected fault requires successful acceptance"
        if fault == "after_acceptance":
            raise httpx.ReadTimeout("synthetic accepted reply lost", request=request)
        if fault == "during_body":
            self.interrupted = InterruptedBody(response.content)
            return httpx.Response(200, headers=response.headers, stream=self.interrupted)
        return httpx.Response(
            response.status_code, headers=response.headers, content=response.content,
        )


@dataclass
class LossHarness:
    """Keep only test-scoped components for controlled transport and session evidence."""

    service: SessionService
    clock: VirtualClock
    factory: RunnerFactory
    relay: ResponseLossRelay
    transport: BoundedJSONTransport


    def submit(
        self, event: dict[str, Any], sequence: int, token: str | None = None,
    ) -> tuple[int, Any]:
        """Submit one synthetic event through the production bounded decoder.

        Args:
            event (dict[str, Any]): Version-one synthetic event.
            sequence (int): Explicit caller sequence; never inferred from server state.
            token (str | None): Owner token from an acknowledged start response.
        """
        headers = {"Content-Type": "application/json", "X-Event-Sequence": str(sequence)}
        if token is not None:
            headers["X-Session-Token"] = token
        return self.transport.request("POST", "/v1/events", event, headers)


    def cancel(self, sequence: int, token: str) -> tuple[int, Any]:
        """Request explicit owner cancellation through the same bounded client.

        Args:
            sequence (int): Caller-selected next sequence for cancellation.
            token (str): Owner token from an acknowledged start response.
        """
        return self.transport.request("DELETE", "/v1/session", headers={
            "X-Event-Sequence": str(sequence), "X-Session-Token": token,
        })


def event(kind: str, **fields: Any) -> dict[str, Any]:
    """Create a version-one event using only synthetic values.

    Args:
        kind (str): Event type selected by a test.
        **fields (Any): Required fields for that event type.
    """
    return {"schema_version": "1.0.0", "type": kind, **fields}


def start() -> dict[str, Any]:
    """Create a valid synthetic start without any real participant identity."""
    return event(
        "start", session_id="synthetic", participant_id="synthetic", session_start_seconds=0,
    )


def sensor() -> dict[str, Any]:
    """Create one synthetic heart-rate event without running feature extraction."""
    return event("heart_rate", time=0, heart_rate=60)


def finish() -> dict[str, Any]:
    """Create a zero-duration explicit finish for the recording fake."""
    return event("finish", session_end_seconds=0)
