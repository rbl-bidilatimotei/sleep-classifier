import json
from pathlib import Path
from unittest.mock import patch

import httpx2 as httpx
import pytest
from fastapi.testclient import TestClient
from test_bundle_loader import bundle_dir as bundle_dir
from test_bundle_loader import checkpoint as checkpoint
from test_cpu_bundle_contract import cpu_bundle_dir as cpu_bundle_dir

from sleep_classifier.cpu_recovery_audit import CPURecoveryAudit
from sleep_classifier.http_replay_validation import load_replay_events
from sleep_classifier.http_service import create_app
from sleep_classifier.http_transport import HTTPReplayError
from sleep_classifier.raw_session_runner import RawSessionRunner
from sleep_classifier.service_config import ServiceConfig
from sleep_classifier.service_sessions import SessionService


class LocalServiceExchange:
    """Connect the live audit logic to actual routes in a socket-free CPU test."""

    def __init__(self, server: TestClient, tamper: str | None) -> None:
        """Bind real routes and one optionally altered replay response.

        Args:
            server (TestClient): Active CPU synthetic service.
            tamper (str | None): Replay field to alter, or normal service behavior.
        """
        self.server = server
        self.tamper = tamper
        self.requests = 0


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Forward a real observer request and record the transport boundary.

        Args:
            request (httpx.Request): Exact request created by the recovering client.
        """
        self.requests += 1
        reply = self.server.request(request.method, request.url.path, content=request.content,
                                    headers=dict(request.headers))
        headers = dict(reply.headers)
        content = reply.content
        if headers.get("x-response-replayed") == "true":
            if self.tamper == "flag":
                headers["x-response-replayed"] = "false"
            elif self.tamper == "body":
                content += b" "
        return httpx.Response(reply.status_code, headers=headers, content=content)


@pytest.mark.parametrize("tamper", [None, "flag", "body"])
def test_audit_uses_real_cpu_receipts_and_rejects_altered_replay(
    cpu_bundle_dir: Path, tamper: str | None,
) -> None:
    """Run the operator harness against a synthetic CPU model and check proof conditions.

    Args:
        cpu_bundle_dir (Path): Temporary random-weight CPU fixture.
        tamper (str | None): Optional change to a real replay response.
    """
    examples = Path(__file__).resolve().parents[1] / "examples/raw-session/session.jsonl"
    events = load_replay_events(examples, 76, 4096)
    manifest = json.loads((cpu_bundle_dir / "manifest.json").read_text())
    service = SessionService(ServiceConfig(bundle_dir=cpu_bundle_dir))
    audit = CPURecoveryAudit(8000, manifest, events)
    with TestClient(create_app(service=service)) as server:
        wire = LocalServiceExchange(server, tamper)
        with patch.object(RawSessionRunner, "handle", autospec=True,
                          side_effect=RawSessionRunner.handle) as handle:
            if tamper is not None:
                pattern = "audit_(prediction_receipt|receipt_body)"
                with pytest.raises(HTTPReplayError, match=pattern):
                    audit.run(wire)
                return
            result = audit.run(wire)
            assert handle.call_count == 152
    assert wire.requests == 153 and result["records_match"]
    assert result["control"]["event_requests"] == 76
    assert result["fault"]["event_requests"] == 77
    assert result["fault"]["exact_receipt_recovered"]
    assert result["predicted_epochs"] == 2 and result["skipped_epochs"] == 1
    assert "session_token" not in json.dumps(result)
