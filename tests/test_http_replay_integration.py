import json
from pathlib import Path
from unittest.mock import Mock

import httpx2 as httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from test_bundle_loader import bundle_dir as bundle_dir
from test_bundle_loader import checkpoint as checkpoint
from test_cpu_bundle_contract import cpu_bundle_dir as cpu_bundle_dir

from sleep_classifier.bundle_runtime import RuntimeIdentity
from sleep_classifier.http_replay import HTTPReplayExperiment
from sleep_classifier.http_service import create_app
from sleep_classifier.service_config import ServiceConfig
from sleep_classifier.service_sessions import SessionService

ROOT = Path(__file__).resolve().parents[1]


class ApplicationTransport:
    """Bridge the real client to the in-process API without opening network sockets."""

    def __init__(self, client: TestClient) -> None:
        """Retain the application whose lifecycle is managed by the test.

        Args:
            client (TestClient): Active FastAPI test client.
        """
        self.client = client


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Submit exact bytes and headers to the application routes.

        Args:
            request (httpx.Request): Replay client's outbound request.
        """
        reply = self.client.request(request.method, request.url.path,
                                    headers=dict(request.headers), content=request.content)
        return httpx.Response(reply.status_code, headers=dict(reply.headers), content=reply.content)


def test_client_completes_real_cpu_application_session(
    tmp_path: Path, cpu_bundle_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check real CPU responses while forbidding model restoration in the replay client.

    Args:
        tmp_path (Path): Temporary evidence directory.
        cpu_bundle_dir (Path): Random-weight, version-1.1 synthetic CPU fixture.
        monkeypatch (pytest.MonkeyPatch): Guards for client-only model and runtime operations.
    """
    settings = {
        "base_url": "http://testserver",
        "events_path": str(ROOT / "examples/raw-session/session.jsonl"),
        "bundle_dir": str(cpu_bundle_dir), "output_dir": str(tmp_path / "acceptance"),
        "request_timeout_seconds": 10, "max_events": 1000, "max_line_bytes": 4096,
        "max_response_bytes": 262144,
    }
    config = tmp_path / "replay.yaml"
    config.write_text(yaml.safe_dump(settings))
    service = SessionService(ServiceConfig(bundle_dir=cpu_bundle_dir))
    with TestClient(create_app(service=service)) as client:
        assert client.get("/readyz").status_code == 200
        # Startup has already restored the server model; the observer must not restore one
        import torch

        monkeypatch.setattr(torch, "load",
                            Mock(side_effect=AssertionError("Client loaded weights")))
        monkeypatch.setattr(RuntimeIdentity, "verify",
                            Mock(side_effect=AssertionError("Client verified its own runtime")))
        transport = httpx.MockTransport(ApplicationTransport(client))
        report_path = HTTPReplayExperiment(config).run(transport)
        assert client.get("/readyz").json() == {"ready": True, "reason": None}
        assert service._session is None

    report = json.loads(report_path.read_text())
    assert report["status"] == "passed" and report["input_events"] == 76
    assert report["response_records"] == 5
    assert report["predicted_epochs"] == 2 and report["skipped_epochs"] == 1
    assert report["server_reported_integrity"]["weights_unchanged"] is True
    records = (report_path.parent / "responses.jsonl").read_text()
    assert '"session_token"' not in records
    assert '"type": "prediction"' in records
