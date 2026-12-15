import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import httpx2 as httpx
import pytest
from fastapi.testclient import TestClient
from http_response_loss_support import InterruptedBody
from test_bundle_loader import bundle_dir as bundle_dir
from test_bundle_loader import checkpoint as checkpoint
from test_cpu_bundle_contract import cpu_bundle_dir as cpu_bundle_dir

from sleep_classifier.bundle_runtime import RuntimeIdentity
from sleep_classifier.http_service import create_app
from sleep_classifier.raw_session_runner import RawSessionRunner
from sleep_classifier.recovering_session_client import RecoveringSessionClient
from sleep_classifier.service_config import ServiceConfig
from sleep_classifier.service_sessions import SessionService


class AcceptedReplyLoss:
    """Bridge the real client and service while losing one already-accepted synthetic reply."""

    def __init__(self, server: TestClient, target: int, fault: str) -> None:
        """Select one original response boundary without altering application behavior.

        Args:
            server (TestClient): Real CPU application with its startup lifecycle already complete.
            target (int): Event ordinal whose original reply is lost.
            fault (str): Accepted transport failure, interrupted body, or invalid JSON.
        """
        self.server, self.target, self.fault = server, target, fault
        self.requests: list[httpx.Request] = []
        self.target_bodies: list[bytes] = []
        self.target_flags: list[str] = []
        self.stream: InterruptedBody | None = None


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Forward exact bytes once and inject the chosen original delivery failure.

        Args:
            request (httpx.Request): Original event or the sole possible recovery attempt.
        """
        self.requests.append(request)
        reply = self.server.request(request.method, request.url.path, content=request.content,
                                    headers=dict(request.headers))
        assert reply.status_code == 200, reply.text
        if int(request.headers["X-Event-Sequence"]) == self.target:
            self.target_bodies.append(reply.content)
            self.target_flags.append(reply.headers["X-Response-Replayed"])
            if len(self.target_bodies) == 1:
                if self.fault == "after":
                    raise httpx.ReadTimeout("synthetic accepted reply lost", request=request)
                if self.fault == "partial":
                    self.stream = InterruptedBody(reply.content)
                    return httpx.Response(200, stream=self.stream, headers=reply.headers)
                return httpx.Response(200, content=b"{", headers=reply.headers)
        return httpx.Response(reply.status_code, content=reply.content, headers=reply.headers)


    def assert_recovery(self, event_count: int) -> None:
        """Check exact replay identity and the sole extra request in the captured exchange.

        Args:
            event_count (int): Count of original planned events before the injected delivery loss.
        """
        assert self.target_bodies[0] == self.target_bodies[1]
        assert self.target_flags == ["false", "true"]
        assert len(self.requests) == event_count + 1
        attempts = [request for request in self.requests
                    if int(request.headers["X-Event-Sequence"]) == self.target]
        assert attempts[0].content == attempts[1].content
        assert list(attempts[0].headers.raw) == list(attempts[1].headers.raw)
        assert all(request.method == "POST" for request in self.requests)
        assert self.stream is None or self.stream.closed


def run_generation(client: RecoveringSessionClient) -> list[dict[str, Any]]:
    """Collect token-free outputs while checking suppression of each repeated confirmed call.

    Args:
        client (RecoveringSessionClient): New production-client generation with one injected fault.
    """
    records: list[dict[str, Any]] = []
    for sequence in range(client.event_count):
        records.extend(client.submit(sequence))
        assert client.submit(sequence) == []
    assert client.completed and client.retry_count == 1
    assert client.accepted_events == client.event_count
    return records


@pytest.mark.parametrize("boundary", ["sensor", "prediction", "finish"])
@pytest.mark.parametrize("fault", ["after", "partial", "invalid_json"])
def test_real_cpu_receipt_recovery_matches_direct_predictions_without_duplicate_delivery(
    cpu_bundle_dir: Path, monkeypatch: pytest.MonkeyPatch, boundary: str, fault: str,
) -> None:
    """Recover through real routes and receipts while executing each original model event once.

    Args:
        cpu_bundle_dir (Path): Isolated random-weight synthetic CPU bundle.
        monkeypatch (pytest.MonkeyPatch): Client model-loading and external-network guards.
        boundary (str): Sensor, prediction-emitting progress, or terminal operation.
        fault (str): Original accepted response delivery failure.
    """
    root = Path(__file__).resolve().parents[1]
    events = [json.loads(line) for line in
              (root / "examples/raw-session/session.jsonl").read_text().splitlines()]
    manifest = json.loads((cpu_bundle_dir / "manifest.json").read_text())
    assert manifest["runtime"]["validated_device"] == "cpu"
    service = SessionService(ServiceConfig(bundle_dir=cpu_bundle_dir))
    with TestClient(create_app(service=service)) as server:
        assert service._bundle is not None
        direct = RawSessionRunner(service._bundle)
        per_event = [direct.handle(event) for event in events]
        target = 1 if boundary == "sensor" else len(events) - 1
        if boundary == "prediction":
            target = next(index for index, records in enumerate(per_event)
                          if any(record["type"] == "prediction" for record in records))
        relay = AcceptedReplyLoss(server, target, fault)

        monkeypatch.setattr("torch.load", Mock(side_effect=AssertionError("Client loaded a model")))
        monkeypatch.setattr(RuntimeIdentity, "verify",
                            Mock(side_effect=AssertionError("Client verified its own runtime")))
        monkeypatch.setattr(httpx.HTTPTransport, "handle_request",
                            Mock(side_effect=AssertionError("External network request")))
        with patch.object(RawSessionRunner, "handle", autospec=True,
                          side_effect=RawSessionRunner.handle) as handle:
            with RecoveringSessionClient("http://testserver", manifest, events,
                                         transport=httpx.MockTransport(relay)) as client:
                actual = run_generation(client)
            assert handle.call_count == len(events)

    assert actual == [record for records in per_event for record in records]
    assert actual[-1]["predicted_epochs"] == 2 and actual[-1]["skipped_epochs"] == 1
    assert actual[-1]["integrity"]["weights_unchanged"]
    assert not actual[-1]["integrity"]["gradients_created"]
    relay.assert_recovery(len(events))
