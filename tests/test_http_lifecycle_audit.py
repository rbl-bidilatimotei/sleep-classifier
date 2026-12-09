import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx2 as httpx
import pytest
import yaml

from sleep_classifier import http_lifecycle_audit
from sleep_classifier.http_lifecycle_audit import (
    HTTPServiceAuditConfig,
    HTTPServiceLifecycleAudit,
    main,
)
from sleep_classifier.http_transport import HTTPReplayError

TOKEN = "private-audit-owner-token"


class SyntheticLifecycleService:
    """Model the public ownership contract without a network or model implementation."""

    def __init__(self, mode: str = "success", fail_at: int = 0) -> None:
        """Select a deterministic injected failure.

        Args:
            mode (str): Readiness, protocol, or transport failure scenario.
            fail_at (int): One-based request position for an injected error.
        """
        self.mode = mode
        self.fail_at = fail_at
        self.requests: list[httpx.Request] = []
        self.token: str | None = None
        self.identity: dict[str, Any] | None = None
        self.starts = 0


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Apply strict public session behavior to one synthetic request.

        Args:
            request (httpx.Request): Mock-transport request from the audit.
        """
        self.requests.append(request)
        position = len(self.requests)
        assert request.headers["Accept-Encoding"] == "identity"
        if self.mode == "timeout" and position == self.fail_at:
            raise httpx.ReadTimeout(TOKEN, request=request)
        if request.url.path == "/readyz":
            if self.mode == "not_ready":
                return httpx.Response(503, json={"ready": False, "reason": "no_bundle"})
            if self.mode == "numeric_ready":
                return httpx.Response(200, json={"ready": 1, "reason": None})
            return httpx.Response(200, json={"ready": True, "reason": None})
        if self.mode == "unexpected" and position == self.fail_at:
            return httpx.Response(418, json={"error": TOKEN})
        if self.mode == "oversized" and position == self.fail_at:
            return httpx.Response(200, content=b"x" * 262145,
                                  headers={"Content-Type": "application/json"})
        event = json.loads(request.content) if request.content else None
        if event is not None and event["type"] == "start":
            return self._start(event)
        return self._owner_request(request)


    def _start(self, event: dict[str, Any]) -> httpx.Response:
        """Create an owner or reject a competitor without changing ownership.

        Args:
            event (dict[str, Any]): Synthetic start event.
        """
        if self.token is not None:
            return httpx.Response(409, json={"error": "session_active"})
        self.starts += 1
        self.token = TOKEN if self.starts == 1 else TOKEN + "-recovery"
        if self.mode == "collision_token" and self.starts == 1:
            self.token = "audit-invalid"
        self.identity = {key: event[key] for key in ("session_id", "participant_id")}
        record = {
            "schema_version": "1.0.0", "bundle_id": "synthetic-bundle",
            "artifact_role": "evaluation_fold", **self.identity,
            "type": "session_started", "checkpoint_sha256": "a" * 64,
            "coverage_profile": "moderate-v1", "class_names": ["wake", "light", "deep", "REM"],
        }
        if self.mode == "wrong_identity":
            record["bundle_id"] = "other-bundle"
        return httpx.Response(200, json={"session_token": self.token, "next_sequence": 1,
                                        "records": [record]})


    def _owner_request(self, request: httpx.Request) -> httpx.Response:
        """Reject ownership or sequence errors before planned cancellation or finish.

        Args:
            request (httpx.Request): Synthetic owner request.
        """
        if self.token is None:
            return httpx.Response(409, json={"error": "no_active_session"})
        if request.headers.get("X-Session-Token") != self.token:
            return httpx.Response(403, json={"error": "invalid_owner"})
        if request.headers["X-Event-Sequence"] != "1":
            return httpx.Response(409, json={"error": "sequence_conflict"})
        if request.method == "DELETE":
            self.token = None
            return httpx.Response(200, json={"status": "cancelled"})
        record = {
            "schema_version": "1.0.0", "bundle_id": "synthetic-bundle",
            "artifact_role": "evaluation_fold", **(self.identity or {}),
            "type": "session_finished", "emitted_epochs": 0, "predicted_epochs": 0,
            "skipped_epochs": 0, "duplicate_events": 0, "discarded_tail_events": 0,
            "peak_buffered_events": 0, "max_buffered_events": 8192,
            "integrity": {"state_sha256": "b" * 64, "weights_unchanged": True,
                          "evaluation_mode": True, "gradients_created": False},
        }
        if self.mode == "invalid_integrity":
            record["integrity"]["weights_unchanged"] = False
        token, self.token = self.token, None
        return httpx.Response(200, json={"session_token": token, "next_sequence": 2,
                                        "records": [record]})


@pytest.fixture
def audit_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create local synthetic metadata and forbid model or runtime restoration.

    Args:
        tmp_path (Path): Isolated test directory.
        monkeypatch (pytest.MonkeyPatch): Scoped synthetic dependency replacements.
    """
    import torch

    from sleep_classifier.bundle_runtime import RuntimeIdentity

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    manifest: dict[str, Any] = {
        "bundle_id": "synthetic-bundle", "artifact_role": "evaluation_fold",
        "files": {"checkpoint": {"sha256": "a" * 64}},
        "model": {"class_names": ["wake", "light", "deep", "REM"]},
        "runtime": {"validated_device": "cpu"},
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(http_lifecycle_audit, "inspect_bundle", Mock(return_value=manifest))
    monkeypatch.setattr(torch, "load", Mock(side_effect=AssertionError("No model load allowed")))
    monkeypatch.setattr(RuntimeIdentity, "verify",
                        Mock(side_effect=AssertionError("No runtime restoration allowed")))
    settings = {
        "base_url": "http://127.0.0.1:8000", "bundle_dir": "bundle", "output_dir": "audit/run-01",
        "request_timeout_seconds": 10, "max_response_bytes": 262144, "session_id": "audit-demo",
    }
    config = tmp_path / "audit.yaml"
    config.write_text(yaml.safe_dump(settings))
    return config


def test_success_preserves_token_free_bounded_case_evidence(audit_config: Path) -> None:
    """Prove explicit cancellation and a fresh zero-duration completion without sensor inputs.

    Args:
        audit_config (Path): Synthetic audit settings and metadata fixture.
    """
    server = SyntheticLifecycleService()
    path = HTTPServiceLifecycleAudit(audit_config).run(httpx.MockTransport(server))
    report = json.loads(path.read_text())
    assert report["status"] == "passed" and report["request_count"] == 12
    assert report["completed_cases"] == len(report["cases"]) == 11
    assert all(case["passed"] for case in report["cases"])
    assert report["planned_owner_cancellation_passed"] is True
    assert report["automatic_cleanup_requests"] == report["automatic_retries"] == 0
    assert report["sensor_events_submitted"] == report["prediction_epochs_requested"] == 0
    assert report["server_reported_integrity"]["weights_unchanged"] is True
    assert server.token is None and server.starts == 2
    assert TOKEN not in path.read_text() and "session_token" not in path.read_text()
    assert [request.method for request in server.requests].count("DELETE") == 3


@pytest.mark.parametrize("mode", ["not_ready", "numeric_ready"])
def test_readiness_failure_creates_no_output(audit_config: Path, mode: str) -> None:
    """Reject unavailable or malformed readiness before starting a session.

    Args:
        audit_config (Path): Synthetic audit settings and metadata fixture.
        mode (str): Readiness response scenario.
    """
    server = SyntheticLifecycleService(mode)
    with pytest.raises(HTTPReplayError, match="audit_service_not_ready"):
        HTTPServiceLifecycleAudit(audit_config).run(httpx.MockTransport(server))
    assert len(server.requests) == 1 and server.starts == 0
    assert not HTTPServiceAuditConfig.load(audit_config).output_dir.exists()


@pytest.mark.parametrize("mode,position,code", [
    ("timeout", 2, "http_transport_failed"),
    ("timeout", 4, "http_transport_failed"),
    ("unexpected", 3, "audit_case_mismatch"),
    ("oversized", 2, "response_too_large"),
    ("wrong_identity", 0, "audit_protocol_invalid"),
    ("invalid_integrity", 0, "audit_protocol_invalid"),
])
def test_failure_retains_sanitized_evidence_without_cleanup(
    audit_config: Path, mode: str, position: int, code: str,
) -> None:
    """Stop immediately on unexpected failures without retrying or cancelling ownership.

    Args:
        audit_config (Path): Synthetic audit settings and metadata fixture.
        mode (str): Injected response failure.
        position (int): One-based request index for the failure.
        code (str): Required sanitized failure code.
    """
    server = SyntheticLifecycleService(mode, position)
    with pytest.raises(HTTPReplayError) as caught:
        HTTPServiceLifecycleAudit(audit_config).run(httpx.MockTransport(server))
    assert caught.value.code == code
    path = caught.value.report_path
    assert path is not None
    report = json.loads(path.read_text())
    assert report["status"] == "failed" and report["failure_code"] == code
    assert report["automatic_cleanup_requests"] == report["automatic_retries"] == 0
    assert not report["cases"][-1]["passed"]
    assert TOKEN not in path.read_text() and TOKEN not in str(caught.value)
    if position:
        assert len(server.requests) == position
    if mode != "invalid_integrity":
        assert all(request.method != "DELETE" for request in server.requests)


def test_existing_output_fails_before_network(audit_config: Path) -> None:
    """Retain immutable completed audit evidence rather than overwriting it.

    Args:
        audit_config (Path): Synthetic audit settings and metadata fixture.
    """
    experiment = HTTPServiceLifecycleAudit(audit_config)
    server = SyntheticLifecycleService()
    report = experiment.run(httpx.MockTransport(server))
    before = report.read_bytes()
    other = SyntheticLifecycleService()
    with pytest.raises(HTTPReplayError, match="output_exists"):
        experiment.run(httpx.MockTransport(other))
    assert other.requests == [] and report.read_bytes() == before


@pytest.mark.parametrize("changes", [
    {"request_timeout_seconds": True}, {"request_timeout_seconds": 0},
    {"request_timeout_seconds": float("inf")}, {"request_timeout_seconds": float("nan")},
    {"max_response_bytes": True}, {"max_response_bytes": 0}, {"max_response_bytes": 1048577},
    {"session_id": ""}, {"session_id": "é"}, {"session_id": "a" * 101},
    {"session_id": "unsafe\n"}, {"base_url": "http://user:password@localhost"},
    {"base_url": "http://localhost/path"}, {"base_url": "http://localhost/?secret=yes"},
    {"bundle_dir": ""}, {"output_dir": 2}, {"unknown": True},
])
def test_invalid_settings_are_rejected(audit_config: Path, changes: dict[str, Any]) -> None:
    """Reject unsupported intent and invalid transport bounds before any service call.

    Args:
        audit_config (Path): Synthetic audit settings and metadata fixture.
        changes (dict[str, Any]): Invalid configuration updates.
    """
    settings = yaml.safe_load(audit_config.read_text())
    settings.update(changes)
    audit_config.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError):
        HTTPServiceLifecycleAudit(audit_config)


@pytest.mark.parametrize("output", ["bundle/inside", "."])
def test_output_cannot_replace_expected_local_sources(audit_config: Path, output: str) -> None:
    """Reject protected bundle or configuration destinations before HTTP mutation.

    Args:
        audit_config (Path): Synthetic audit settings and metadata fixture.
        output (str): Unsafe destination relative to the audit config.
    """
    settings = yaml.safe_load(audit_config.read_text())
    settings["output_dir"] = output
    audit_config.write_text(yaml.safe_dump(settings))
    server = SyntheticLifecycleService()
    with pytest.raises(HTTPReplayError):
        HTTPServiceLifecycleAudit(audit_config).run(httpx.MockTransport(server))
    assert server.requests == []


def test_cli_requires_explicit_audit_intent(audit_config: Path) -> None:
    """Keep the command inert unless the operator supplies the run flag.

    Args:
        audit_config (Path): Synthetic audit settings and metadata fixture.
    """
    with pytest.raises(SystemExit) as caught:
        main(["--config", str(audit_config)])
    assert caught.value.code == 2


def test_existing_foreign_session_is_never_cancelled(audit_config: Path) -> None:
    """Stop after a busy initial start without touching another caller's session.

    Args:
        audit_config (Path): Synthetic audit settings and metadata fixture.
    """
    server = SyntheticLifecycleService()
    server.token = TOKEN
    with pytest.raises(HTTPReplayError) as caught:
        HTTPServiceLifecycleAudit(audit_config).run(httpx.MockTransport(server))
    report = json.loads(caught.value.report_path.read_text())
    assert report["failed_case"] == "start" and report["request_count"] == 2
    assert report["completed_cases"] == 0
    assert all(request.method != "DELETE" for request in server.requests)
    assert server.token == TOKEN


def test_invalid_token_probe_cannot_accidentally_use_the_real_owner(audit_config: Path) -> None:
    """Select a different invalid credential when the owner equals the default probe value.

    Args:
        audit_config (Path): Synthetic audit settings and metadata fixture.
    """
    server = SyntheticLifecycleService("collision_token")
    report_path = HTTPServiceLifecycleAudit(audit_config).run(httpx.MockTransport(server))
    assert json.loads(report_path.read_text())["status"] == "passed"
    assert server.requests[3].headers["X-Session-Token"] == "audit-invalid-other"
    assert "audit-invalid" not in report_path.read_text()


class BundleChangingService(SyntheticLifecycleService):
    """Change expected local bytes after the final response for an integrity regression."""

    def __init__(self, path: Path) -> None:
        """Retain the expected manifest selected by the synthetic config.

        Args:
            path (Path): Temporary expected manifest file.
        """
        super().__init__()
        self.path = path


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Mutate the expected manifest only after the fixed request sequence completes.

        Args:
            request (httpx.Request): Next synthetic audit request.
        """
        response = super().__call__(request)
        if len(self.requests) == 12:
            self.path.write_text('{"changed":true}')
        return response


def test_expected_bundle_change_cannot_publish_a_pass(audit_config: Path) -> None:
    """Retain failed integrity evidence even when all planned HTTP cases passed.

    Args:
        audit_config (Path): Synthetic audit settings and metadata fixture.
    """
    manifest_path = HTTPServiceAuditConfig.load(audit_config).bundle_dir / "manifest.json"
    server = BundleChangingService(manifest_path)
    with pytest.raises(HTTPReplayError) as caught:
        HTTPServiceLifecycleAudit(audit_config).run(httpx.MockTransport(server))
    assert caught.value.code == "expected_bundle_changed"
    report = json.loads(caught.value.report_path.read_text())
    assert report["status"] == "failed" and report["failed_case"] == "bundle_integrity"
    assert report["completed_cases"] == 11 and report["request_count"] == 12
    assert server.token is None
