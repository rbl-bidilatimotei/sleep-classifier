import hashlib
import json
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
import yaml

from sleep_classifier import http_replay
from sleep_classifier.http_replay import (
    HTTPReplayConfig,
    HTTPReplayError,
    HTTPReplayExperiment,
    main,
)

TOKEN = "private-session-owner-token"


class ReplayServer:
    """Serve synthetic protocol replies and retain requests only in test memory."""

    def __init__(self, mode: str = "success") -> None:
        """Select a deterministic failure or successful completion.

        Args:
            mode (str): Reply scenario used by the test.
        """
        self.mode = mode
        self.requests: list[httpx.Request] = []


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Respond without using a network or loading model weights.

        Args:
            request (httpx.Request): Mock-transport request.
        """
        self.requests.append(request)
        if request.url.path == "/readyz":
            if self.mode == "not_ready":
                return httpx.Response(503, json={"ready": False, "reason": "no_bundle"})
            if self.mode == "redirect":
                return httpx.Response(302, headers={"Location": "https://secret.invalid"})
            if self.mode == "transport":
                raise httpx.ConnectError(TOKEN, request=request)
            if self.mode == "extra_ready":
                return httpx.Response(200, json={"ready": True, "reason": None, "extra": TOKEN})
            return httpx.Response(200, json={"ready": True, "reason": None})
        sequence = int(request.headers["X-Event-Sequence"])
        assert request.headers.get("X-Session-Token") == (TOKEN if sequence else None)
        if sequence == 1:
            if self.mode == "oversized":
                return httpx.Response(200, content=b"x" * 1025,
                                      headers={"Content-Type": "application/json"})
            if self.mode == "invalid_json":
                return httpx.Response(200, content=b'{"session_token":"' + TOKEN.encode() + b'",',
                                      headers={"Content-Type": "application/json"})
            if self.mode == "invalid_record":
                return httpx.Response(200, json={"session_token": TOKEN, "next_sequence": 2,
                                                "records": [{"secret": TOKEN}]})
            if self.mode == "http_error":
                return httpx.Response(409, json={"error": TOKEN})
            if self.mode == "event_transport":
                raise httpx.ReadTimeout(TOKEN, request=request)
        record = self._record(sequence)
        return httpx.Response(200, json={"session_token": TOKEN,
                                        "next_sequence": sequence + 1, "records": [record]})


    @staticmethod
    def _record(sequence: int) -> dict[str, Any]:
        """Build a minimal valid zero-duration lifecycle record.

        Args:
            sequence (int): Request index selecting start or completion.
        """
        record: dict[str, Any] = {
            "schema_version": "1.0.0", "session_id": "demo", "participant_id": "demo",
            "bundle_id": "synthetic-bundle", "artifact_role": "evaluation_fold",
        }
        if sequence == 0:
            record.update(type="session_started", checkpoint_sha256="a" * 64,
                          coverage_profile="moderate-v1",
                          class_names=["wake", "light", "deep", "REM"])
        else:
            record.update(type="session_finished", emitted_epochs=0, predicted_epochs=0,
                          skipped_epochs=0, duplicate_events=0, discarded_tail_events=0,
                          peak_buffered_events=0, max_buffered_events=8192,
                          integrity={"state_sha256": "b" * 64, "weights_unchanged": True,
                                     "evaluation_mode": True, "gradients_created": False})
        return record


@pytest.fixture
def replay_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create bounded synthetic files and replace only metadata inspection.

    Args:
        tmp_path (Path): Isolated test directory.
        monkeypatch (pytest.MonkeyPatch): Scoped metadata replacement.
    """
    manifest: dict[str, Any] = {
        "bundle_id": "synthetic-bundle", "artifact_role": "evaluation_fold",
        "files": {"checkpoint": {"sha256": "a" * 64}},
        "model": {"class_names": ["wake", "light", "deep", "REM"]},
        "runtime": {"validated_device": "cpu"},
    }
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(http_replay, "inspect_bundle", MetadataInspector(manifest))
    events = [
        {"schema_version": "1.0.0", "type": "start", "session_id": "demo",
         "participant_id": "demo", "session_start_seconds": 0},
        {"schema_version": "1.0.0", "type": "finish", "session_end_seconds": 0},
    ]
    (tmp_path / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8",
    )
    settings = {"base_url": "http://127.0.0.1:8000", "events_path": "events.jsonl",
                "bundle_dir": "bundle", "output_dir": "evidence/run", "max_events": 1000,
                "request_timeout_seconds": 10, "max_line_bytes": 4096,
                "max_response_bytes": 1024}
    config = tmp_path / "replay.yaml"
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return config


class MetadataInspector:
    """Return inspected metadata without constructing a model."""

    def __init__(self, manifest: dict[str, Any]) -> None:
        """Retain synthetic metadata.

        Args:
            manifest (dict[str, Any]): Expected bundle identity.
        """
        self.manifest = manifest


    def __call__(self, path: Path) -> dict[str, Any]:
        """Return metadata for the synthetic bundle.

        Args:
            path (Path): Bundle location supplied by the client.
        """
        return self.manifest


def test_success_records_token_free_evidence(replay_config: Path) -> None:
    """Retain complete hashed evidence while ownership stays in memory.

    Args:
        replay_config (Path): Isolated synthetic replay configuration.
    """
    server = ReplayServer()
    report_path = HTTPReplayExperiment(replay_config).run(httpx.MockTransport(server))
    report = json.loads(report_path.read_text())
    responses = (report_path.parent / "responses.jsonl").read_bytes()
    assert report["status"] == "passed"
    assert report["accepted_events"] == report["response_records"] == 2
    assert report["responses_sha256"] == hashlib.sha256(responses).hexdigest()
    assert report["observed_checkpoint_match"] is True
    assert report["server_reported_integrity"]["weights_unchanged"] is True
    assert TOKEN not in report_path.read_text() + responses.decode()
    assert [request.url.path for request in server.requests] == [
        "/readyz", "/v1/events", "/v1/events",
    ]


@pytest.mark.parametrize(("mode", "code"), [
    ("not_ready", "not_ready_no_bundle"), ("redirect", "redirect_rejected"),
    ("transport", "http_transport_failed"), ("extra_ready", "service_not_ready"),
])
def test_readiness_failure_creates_no_output(replay_config: Path, mode: str, code: str) -> None:
    """Leave preflight failures retryable without publishing an empty output directory.

    Args:
        replay_config (Path): Isolated replay configuration.
        mode (str): Synthetic readiness scenario.
        code (str): Expected public failure code.
    """
    server = ReplayServer(mode)
    with pytest.raises(HTTPReplayError, match=code) as caught:
        HTTPReplayExperiment(replay_config).run(httpx.MockTransport(server))
    assert caught.value.report_path is None
    assert len(server.requests) == 1
    assert not (replay_config.parent / "evidence").exists()
    assert TOKEN not in str(caught.value)


@pytest.mark.parametrize(("mode", "code"), [
    ("oversized", "response_too_large"), ("invalid_json", "response_json_invalid"),
    ("invalid_record", "session_response_invalid"), ("http_error", "http_status_409"),
    ("event_transport", "http_transport_failed"),
])
def test_mutation_failure_retains_partial_evidence(
    replay_config: Path, mode: str, code: str,
) -> None:
    """Publish prior validated replies and never retry ambiguous session mutations.

    Args:
        replay_config (Path): Isolated replay configuration.
        mode (str): Synthetic second-event failure.
        code (str): Expected sanitized failure code.
    """
    server = ReplayServer(mode)
    with pytest.raises(HTTPReplayError, match=code) as caught:
        HTTPReplayExperiment(replay_config).run(httpx.MockTransport(server))
    report_path = caught.value.report_path
    assert report_path is not None
    report = json.loads(report_path.read_text())
    assert report["status"] == "failed"
    assert report["accepted_events"] == report["response_records"] == 1
    assert report["failed_event_sequence"] == 1
    assert len(server.requests) == 3
    assert report["automatic_retries"] == 0
    evidence = report_path.read_text() + (report_path.parent / "responses.jsonl").read_text()
    assert TOKEN not in evidence + str(caught.value)
    assert len((report_path.parent / "responses.jsonl").read_text().splitlines()) == 1


def test_output_is_exclusive(replay_config: Path) -> None:
    """Reject a completed destination before making another request.

    Args:
        replay_config (Path): Isolated replay configuration.
    """
    experiment = HTTPReplayExperiment(replay_config)
    report_path = experiment.run(httpx.MockTransport(ReplayServer()))
    original = report_path.read_bytes()
    server = ReplayServer()
    with pytest.raises(HTTPReplayError, match="output_exists"):
        experiment.run(httpx.MockTransport(server))
    assert not server.requests
    assert report_path.read_bytes() == original


@pytest.mark.parametrize(("key", "value"), [
    ("base_url", "http://name:secret@localhost"), ("base_url", "http://localhost/path"),
    ("base_url", "http://localhost?secret=yes"), ("base_url", "http://localhost#secret"),
    ("base_url", "file:///tmp"), ("base_url", "http://localhost:99999"),
    ("max_events", True), ("max_events", 10001), ("max_line_bytes", 65537),
    ("max_response_bytes", 1048577), ("request_timeout_seconds", float("nan")),
    ("request_timeout_seconds", float("inf")), ("request_timeout_seconds", 10 ** 400),
    ("request_timeout_seconds", 61), ("request_timeout_seconds", True),
])
def test_configuration_rejects_unbounded_or_credential_urls(
    replay_config: Path, key: str, value: Any,
) -> None:
    """Validate strict operator limits before client construction.

    Args:
        replay_config (Path): Isolated replay configuration.
        key (str): Setting under test.
        value (Any): Invalid setting value.
    """
    settings = yaml.safe_load(replay_config.read_text())
    settings[key] = value
    replay_config.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError):
        HTTPReplayConfig.load(replay_config)


@pytest.mark.parametrize("output", ["bundle/inside", ".", "events.jsonl/inside"])
def test_protected_paths_are_not_published(replay_config: Path, output: str) -> None:
    """Protect inspected bundles and input files from destination overlap.

    Args:
        replay_config (Path): Isolated replay configuration.
        output (str): Invalid overlapping destination.
    """
    settings = yaml.safe_load(replay_config.read_text())
    settings["output_dir"] = output
    replay_config.write_text(yaml.safe_dump(settings))
    server = ReplayServer()
    with pytest.raises(HTTPReplayError):
        HTTPReplayExperiment(replay_config).run(httpx.MockTransport(server))
    assert not server.requests


def test_input_failure_happens_before_http(replay_config: Path) -> None:
    """Reject malformed events before creating evidence or acquiring server ownership.

    Args:
        replay_config (Path): Isolated replay configuration.
    """
    (replay_config.parent / "events.jsonl").write_text('{"secret":"' + TOKEN + '"}\n')
    server = ReplayServer()
    with pytest.raises(HTTPReplayError, match="input_events_invalid"):
        HTTPReplayExperiment(replay_config).run(httpx.MockTransport(server))
    assert not server.requests
    assert not (replay_config.parent / "evidence").exists()


def test_cli_requires_explicit_run(replay_config: Path) -> None:
    """Require opt-in before a CLI can submit session events.

    Args:
        replay_config (Path): Isolated replay configuration.
    """
    with pytest.raises(SystemExit) as caught:
        main(["--config", str(replay_config)])
    assert caught.value.code == 2


def test_failed_readiness_can_be_retried_after_operator_fix(replay_config: Path) -> None:
    """Permit an explicit rerun after readiness improves without weakening output exclusivity.

    Args:
        replay_config (Path): Isolated replay configuration.
    """
    experiment = HTTPReplayExperiment(replay_config)
    with pytest.raises(HTTPReplayError, match="not_ready_no_bundle"):
        experiment.run(httpx.MockTransport(ReplayServer("not_ready")))
    report = experiment.run(httpx.MockTransport(ReplayServer()))
    assert json.loads(report.read_text())["status"] == "passed"


def test_manifest_change_prevents_success(replay_config: Path) -> None:
    """Detect local manifest mutation before evidence receives a passed status.

    Args:
        replay_config (Path): Isolated replay configuration.
    """
    server = ManifestChangingServer(replay_config.parent / "bundle" / "manifest.json")
    with pytest.raises(HTTPReplayError, match="expected_bundle_changed") as caught:
        HTTPReplayExperiment(replay_config).run(httpx.MockTransport(server))
    assert caught.value.report_path is not None
    report = json.loads(caught.value.report_path.read_text())
    assert report["accepted_events"] == 2
    assert report["status"] == "failed"


class ManifestChangingServer(ReplayServer):
    """Simulate a concurrent local bundle replacement during a remote session."""

    def __init__(self, path: Path) -> None:
        """Select the local manifest to change after the start request.

        Args:
            path (Path): Synthetic manifest file.
        """
        super().__init__()
        self.path = path


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Mutate the manifest while preserving otherwise valid server replies.

        Args:
            request (httpx.Request): Mock-transport request.
        """
        if request.headers.get("X-Event-Sequence") == "1":
            self.path.write_text('{"changed":true}')
        return super().__call__(request)


def test_mps_manifest_is_observed_without_runtime_restore(replay_config: Path) -> None:
    """Allow native MPS server observation without invoking local MPS or CPU loading.

    Args:
        replay_config (Path): Isolated replay configuration.
    """
    experiment = HTTPReplayExperiment(replay_config)
    manifest_path = replay_config.parent / "bundle" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["runtime"]["validated_device"] = "mps"
    inspector = http_replay.inspect_bundle
    assert isinstance(inspector, MetadataInspector)
    inspector.manifest = manifest
    manifest_path.write_text(json.dumps(manifest))
    report_path = experiment.run(httpx.MockTransport(ReplayServer()))
    assert json.loads(report_path.read_text())["declared_device"] == "mps"


def test_compressed_reply_is_rejected_before_body_decode(replay_config: Path) -> None:
    """Reject decompression expansion before response bytes can exceed the configured bound.

    Args:
        replay_config (Path): Synthetic client settings and metadata inspector.
    """
    transport = CompressedReadinessTransport()
    with pytest.raises(HTTPReplayError, match="response_encoding_rejected"):
        HTTPReplayExperiment(replay_config).run(httpx.MockTransport(transport))
    settings = HTTPReplayConfig.load(replay_config)
    assert not settings.output_dir.exists()
    assert transport.calls == 1


class CompressedReadinessTransport:
    """Supply a compressed readiness body despite an explicit identity request."""

    def __init__(self) -> None:
        """Create a tiny compressed reply without network or model operations."""
        import gzip

        self.calls = 0
        self.payload = gzip.compress(b'{"ready":true,"reason":null}')


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Verify encoding negotiation and return an unsupported compressed stream.

        Args:
            request (httpx.Request): Outbound client request.
        """
        self.calls += 1
        assert request.headers["Accept-Encoding"] == "identity"
        headers = {"Content-Type": "application/json", "Content-Encoding": "gzip"}
        return httpx.Response(200, stream=httpx.ByteStream(self.payload), headers=headers)
