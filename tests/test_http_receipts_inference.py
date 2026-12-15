import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from test_bundle_loader import bundle_dir as bundle_dir
from test_bundle_loader import checkpoint as checkpoint
from test_raw_session_runner import bundle as bundle

from sleep_classifier.bundle_loader import EvaluationBundle
from sleep_classifier.http_service import create_app
from sleep_classifier.raw_session_runner import RawSessionRunner
from sleep_classifier.server_receipts import RECOVERY_MODE
from sleep_classifier.service_config import ServiceConfig
from sleep_classifier.service_sessions import SessionService


def test_synthetic_cpu_predictions_and_integrity_replay_without_extra_runner_calls(
    bundle: EvaluationBundle,
) -> None:
    """Preserve actual frozen synthetic predictions when every owned reply is requested twice.

    Args:
        bundle (EvaluationBundle): Isolated random-weight bundle with the test-only CPU resolver.
    """
    events_path = Path(__file__).resolve().parents[1] / "examples/raw-session/session.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    direct = RawSessionRunner(bundle)
    expected = [record for event in events for record in direct.handle(event)]
    service = SessionService(ServiceConfig(bundle_dir=Path("synthetic-not-read")),
                             bundle_factory=Mock(return_value=bundle))
    records: list[dict[str, Any]] = []
    token: str | None = None
    with patch.object(RawSessionRunner, "handle", autospec=True,
                      side_effect=RawSessionRunner.handle) as handle:
        with TestClient(create_app(service=service)) as client:
            for sequence, event in enumerate(events):
                headers = {"Content-Type": "application/json", "X-Response-Recovery": RECOVERY_MODE,
                           "X-Event-Sequence": str(sequence)}
                if token is not None:
                    headers["X-Session-Token"] = token
                body = json.dumps(event).encode()
                original = client.post("/v1/events", content=body, headers=headers)
                assert original.status_code == 200, original.text
                reply = original.json()
                token = reply["session_token"]
                records.extend(reply["records"])
                if sequence:
                    replay = client.post("/v1/events", content=body, headers=headers)
                    assert replay.status_code == 200 and replay.content == original.content
                    assert replay.headers["X-Response-Replayed"] == "true"
            assert handle.call_count == len(events)
    assert records == expected
    assert records[-1]["predicted_epochs"] == 2 and records[-1]["skipped_epochs"] == 1
    assert records[-1]["integrity"]["weights_unchanged"]
    assert not records[-1]["integrity"]["gradients_created"]
