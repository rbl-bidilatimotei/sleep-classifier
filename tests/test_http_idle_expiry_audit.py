import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx2 as httpx
import pytest
import yaml

from sleep_classifier import http_idle_expiry_audit
from sleep_classifier.http_idle_expiry_audit import HTTPIdleAuditConfig, HTTPIdleExpiryAudit, main
from sleep_classifier.http_transport import HTTPReplayError

TOKEN = "private-idle-owner-token"


class VirtualClock:
    """Advance deterministic time without wall-clock sleeps."""

    def __init__(self) -> None:
        """Create an arbitrary monotonic origin and empty wait evidence."""
        self.value = 100.0
        self.waits: list[float] = []


    def now(self) -> float:
        """Return the current deterministic monotonic time."""
        return self.value


    def sleep(self, seconds: float) -> None:
        """Advance virtual time by the exact bounded requested wait.

        Args:
            seconds (float): Requested nonnegative delay.
        """
        self.waits.append(seconds)
        self.value += seconds


class SyntheticIdleService:
    """Model the public expiry behavior without real transport or model execution."""

    def __init__(self, clock: VirtualClock, mode: str = "success", fail_at: int = 0) -> None:
        """Retain deterministic server time and an optional injected failure.

        Args:
            clock (VirtualClock): Shared virtual server and observer clock.
            mode (str): Success or controlled contract failure.
            fail_at (int): One-based request position for an injected error.
        """
        self.clock, self.mode, self.fail_at = clock, mode, fail_at
        self.requests: list[httpx.Request] = []
        self.token: str | None = None
        self.activity: float | None = None
        self.identity: dict[str, Any] | None = None
        self.starts = 0


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Apply bounded ownership and lazy expiry rules to one mock request.

        Args:
            request (httpx.Request): Mock-transport request.
        """
        self.requests.append(request)
        position = len(self.requests)
        assert request.headers["Accept-Encoding"] == "identity"
        if self.mode == "timeout" and position == self.fail_at:
            raise httpx.ReadTimeout(TOKEN, request=request)
        if self.mode == "slow_readiness" and position == 4:
            self.clock.value += 1
        if self.mode != "never_expire" and self.activity is not None:
            if self.clock.value - self.activity >= 3:
                self.token = None
                self.activity = None
        if request.url.path == "/readyz":
            if self.mode == "not_ready":
                return httpx.Response(503, json={"ready": False, "reason": "no_bundle"})
            if self.mode == "numeric_ready" and position == 4:
                return httpx.Response(200, json={"ready": 1, "reason": None})
            return httpx.Response(200, json={"ready": True, "reason": None})
        if self.mode == "unexpected" and position == self.fail_at:
            return httpx.Response(418, json={"error": TOKEN})
        event = json.loads(request.content)
        if event["type"] == "start":
            return self._start(event)
        if self.token is None:
            return httpx.Response(409, json={"error": "no_active_session"})
        if request.headers.get("X-Session-Token") != self.token:
            if self.mode == "refresh_rejected":
                self.activity = self.clock.value
            return httpx.Response(403, json={"error": "invalid_owner"})
        return self._finish()


    def _start(self, event: dict[str, Any]) -> httpx.Response:
        """Start a new owner or preserve an existing foreign session.

        Args:
            event (dict[str, Any]): Synthetic zero-duration start event.
        """
        if self.token is not None or self.mode == "foreign_owner":
            return httpx.Response(409, json={"error": "session_active"})
        self.starts += 1
        self.token = TOKEN if self.starts == 1 else TOKEN + "-recovery"
        if self.mode == "token_collision" and self.starts == 1:
            self.token = "audit-invalid"
        self.activity = self.clock.value
        self.identity = {key: event[key] for key in ("session_id", "participant_id")}
        record = {
            "schema_version": "1.0.0", "bundle_id": "synthetic-bundle",
            "artifact_role": "evaluation_fold", **self.identity,
            "type": "session_started", "checkpoint_sha256": "a" * 64,
            "coverage_profile": "moderate-v1", "class_names": ["wake", "light", "deep", "REM"],
        }
        if self.mode == "wrong_identity":
            record["bundle_id"] = "other"
        return httpx.Response(200, json={"session_token": self.token, "next_sequence": 1,
                                        "records": [record]})


    def _finish(self) -> httpx.Response:
        """Finish the recovery owner without any prediction or sensor records."""
        record = {
            "schema_version": "1.0.0", "bundle_id": "synthetic-bundle",
            "artifact_role": "evaluation_fold", **(self.identity or {}),
            "type": "session_finished", "emitted_epochs": 0, "predicted_epochs": 0,
            "skipped_epochs": 0, "duplicate_events": 0, "discarded_tail_events": 0,
            "peak_buffered_events": 0, "max_buffered_events": 8192,
            "integrity": {"state_sha256": "b" * 64, "weights_unchanged": True,
                          "evaluation_mode": True, "gradients_created": False},
        }
        if self.mode == "bad_integrity":
            record["integrity"]["weights_unchanged"] = False
        token, self.token = self.token, None
        return httpx.Response(200, json={"session_token": token, "next_sequence": 2,
                                        "records": [record]})


@pytest.fixture
def idle_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Build synthetic local metadata while forbidding checkpoint and runtime restoration.

    Args:
        tmp_path (Path): Isolated configuration and output parent.
        monkeypatch (pytest.MonkeyPatch): Scoped metadata and execution guards.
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
    monkeypatch.setattr(http_idle_expiry_audit, "inspect_bundle", Mock(return_value=manifest))
    monkeypatch.setattr(torch, "load", Mock(side_effect=AssertionError("No model load allowed")))
    monkeypatch.setattr(RuntimeIdentity, "verify",
                        Mock(side_effect=AssertionError("No runtime validation allowed")))
    service = {"bundle_dir": "/bundle", "max_buffered_events": 8192,
               "max_epochs_per_event": 128, "max_line_bytes": 4096,
               "max_session_events": 2000000, "idle_timeout_seconds": 3}
    (tmp_path / "service.yaml").write_text(yaml.safe_dump(service))
    settings = {"base_url": "http://127.0.0.1:8001", "bundle_dir": "bundle",
                "service_config": "service.yaml", "output_dir": "idle/run-01",
                "request_timeout_seconds": 10, "max_response_bytes": 262144,
                "session_id": "idle-demo"}
    path = tmp_path / "audit.yaml"
    path.write_text(yaml.safe_dump(settings))
    return path


def run_synthetic(config: Path, server: SyntheticIdleService) -> Path:
    """Run the actual audit using virtual waits and a controlled in-memory transport.

    Args:
        config (Path): Synthetic audit settings.
        server (SyntheticIdleService): Controlled mock server and clock.
    """
    return HTTPIdleExpiryAudit(config).run(httpx.MockTransport(server),
                                           clock=server.clock.now, sleep=server.clock.sleep)


def test_success_is_bounded_token_free_and_uses_declared_timing(idle_config: Path) -> None:
    """Require expiry and a completed recovery within the useful nonrefresh observation window.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
    """
    clock = VirtualClock()
    server = SyntheticIdleService(clock)
    path = run_synthetic(idle_config, server)
    report = json.loads(path.read_text())
    assert report["status"] == "passed" and report["request_count"] == 7
    assert report["completed_cases"] == 6 and report["maximum_requests"] == 7
    assert [case["name"] for case in report["cases"]] == [
        "start", "wrong_owner_rejected_during_idle", "post_idle_readiness",
        "expired_owner_rejected", "recovery_start", "recovery_finish",
    ]
    assert all(case["passed"] for case in report["cases"])
    assert report["timing"]["timing_window_valid"] is True
    assert report["timing"]["observed_wait_seconds"] == 3.5
    assert report["timing"]["wrong_owner_request_start_seconds"] == 1
    assert report["timing"]["post_idle_readiness_response_end_seconds"] == 3.5
    assert clock.waits == [1, 2.5] and server.token is None
    assert report["sensor_events_submitted"] == report["prediction_epochs_requested"] == 0
    assert report["automatic_retries"] == report["automatic_cleanup_requests"] == 0
    assert TOKEN not in path.read_text() and "session_token" not in path.read_text()
    assert all(request.method != "DELETE" for request in server.requests)


@pytest.mark.parametrize("mode,code,requests", [
    ("refresh_rejected", "audit_case_mismatch", 5),
    ("never_expire", "audit_case_mismatch", 5),
    ("slow_readiness", "timing_window_missed", 4),
    ("numeric_ready", "audit_case_mismatch", 4),
    ("foreign_owner", "audit_case_mismatch", 2),
    ("wrong_identity", "audit_protocol_invalid", 2),
    ("bad_integrity", "audit_protocol_invalid", 7),
])
def test_failures_stop_without_cleanup_or_retry(
    idle_config: Path, mode: str, code: str, requests: int,
) -> None:
    """Retain partial evidence while preserving uncertain or foreign server ownership.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
        mode (str): Controlled server error scenario.
        code (str): Expected safe failure code.
        requests (int): Exact allowed request count before stopping.
    """
    server = SyntheticIdleService(VirtualClock(), mode)
    with pytest.raises(HTTPReplayError) as caught:
        run_synthetic(idle_config, server)
    assert caught.value.code == code and caught.value.report_path is not None
    report = json.loads(caught.value.report_path.read_text())
    assert report["status"] == "failed" and len(server.requests) == requests
    assert report["automatic_cleanup_requests"] == report["automatic_retries"] == 0
    assert all(request.method != "DELETE" for request in server.requests)
    assert TOKEN not in caught.value.report_path.read_text()
    if mode == "slow_readiness":
        assert report["failed_case"] == "timing_window"
        assert report["cases"][-1]["passed"] is True
        assert report["timing"]["timing_window_valid"] is False


@pytest.mark.parametrize("position", [2, 3, 4, 5, 6, 7])
def test_transport_failure_retains_sanitized_evidence(idle_config: Path, position: int) -> None:
    """Stop immediately after a potentially accepted request without automatic cancellation.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
        position (int): One-based request at which the response is lost.
    """
    server = SyntheticIdleService(VirtualClock(), "timeout", position)
    with pytest.raises(HTTPReplayError) as caught:
        run_synthetic(idle_config, server)
    assert caught.value.code == "http_transport_failed"
    assert caught.value.report_path is not None and len(server.requests) == position
    assert TOKEN not in caught.value.report_path.read_text()


def test_readiness_failure_creates_no_output(idle_config: Path) -> None:
    """Keep retryable preflight and readiness failures outside the evidence destination.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
    """
    server = SyntheticIdleService(VirtualClock(), "not_ready")
    with pytest.raises(HTTPReplayError, match="audit_service_not_ready"):
        run_synthetic(idle_config, server)
    assert not HTTPIdleAuditConfig.load(idle_config).output_dir.exists()
    assert len(server.requests) == 1


def test_wrong_token_probe_avoids_owner_collision(idle_config: Path) -> None:
    """Ensure the deliberately invalid token differs from an unusual valid owner value.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
    """
    server = SyntheticIdleService(VirtualClock(), "token_collision")
    assert json.loads(run_synthetic(idle_config, server).read_text())["status"] == "passed"


@pytest.mark.parametrize("changes", [
    {"base_url": "http://user:secret@localhost"}, {"base_url": "https://localhost/path"},
    {"request_timeout_seconds": True}, {"request_timeout_seconds": float("nan")},
    {"max_response_bytes": True}, {"max_response_bytes": 1048577},
    {"session_id": "bad space"}, {"session_id": "x" * 101},
    {"bundle_dir": ""}, {"extra": 1},
])
def test_invalid_configuration_prevents_execution(
    idle_config: Path, changes: dict[str, Any],
) -> None:
    """Reject unbounded or ambiguous settings before any network operation.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
        changes (dict[str, Any]): Invalid configuration mutations.
    """
    settings = yaml.safe_load(idle_config.read_text())
    settings.update(changes)
    idle_config.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError):
        HTTPIdleExpiryAudit(idle_config)


@pytest.mark.parametrize("timeout", [0.5, 11])
def test_only_short_declared_service_timeouts_are_allowed(
    idle_config: Path, timeout: float,
) -> None:
    """Keep the deliberate audit wait under twelve seconds.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
        timeout (float): Unsupported declared idle timeout.
    """
    service = idle_config.parent / "service.yaml"
    settings = yaml.safe_load(service.read_text())
    settings["idle_timeout_seconds"] = timeout
    service.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="1 to 10"):
        HTTPIdleExpiryAudit(idle_config)


class IncompleteSleeper(VirtualClock):
    """Return early from one requested wait to test bounded failure."""

    def sleep(self, seconds: float) -> None:
        """Record the wait without advancing time.

        Args:
            seconds (float): Requested delay that is intentionally not performed.
        """
        self.waits.append(seconds)


def test_incomplete_sleep_cannot_loop_or_produce_success(idle_config: Path) -> None:
    """Stop after one failed timing attempt and keep the active owner untouched.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
    """
    clock = IncompleteSleeper()
    server = SyntheticIdleService(clock)
    with pytest.raises(HTTPReplayError, match="audit_sleep_incomplete") as caught:
        run_synthetic(idle_config, server)
    assert len(server.requests) == 2 and len(clock.waits) == 1
    assert caught.value.report_path is not None and server.token is not None


class BackwardClock(VirtualClock):
    """Move backward after the initial valid clock observation."""

    def now(self) -> float:
        """Return an invalid backward observation after the first sample."""
        value = self.value
        self.value -= 1
        return value


def test_backward_clock_stops_after_start_without_cleanup(idle_config: Path) -> None:
    """Retain a timing failure without hiding successful initial protocol evidence.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
    """
    server = SyntheticIdleService(BackwardClock())
    with pytest.raises(HTTPReplayError, match="audit_clock_invalid") as caught:
        run_synthetic(idle_config, server)
    assert caught.value.report_path is not None and len(server.requests) == 2
    report = json.loads(caught.value.report_path.read_text())
    assert report["failed_case"] == "start_timing" and report["cases"][0]["passed"] is True


def test_existing_output_is_not_replaced(idle_config: Path) -> None:
    """Reject another run before any request or evidence mutation.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
    """
    first = run_synthetic(idle_config, SyntheticIdleService(VirtualClock()))
    before = first.read_bytes()
    second = SyntheticIdleService(VirtualClock())
    with pytest.raises(HTTPReplayError, match="output_exists"):
        run_synthetic(idle_config, second)
    assert second.requests == [] and first.read_bytes() == before


@pytest.mark.parametrize("output", ["bundle/inside", ".", "service.yaml/inside"])
def test_source_locations_are_protected(idle_config: Path, output: str) -> None:
    """Prevent publication inside or over selected immutable source paths.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
        output (str): Unsafe destination relative to the audit config.
    """
    settings = yaml.safe_load(idle_config.read_text())
    settings["output_dir"] = output
    idle_config.write_text(yaml.safe_dump(settings))
    server = SyntheticIdleService(VirtualClock())
    with pytest.raises(HTTPReplayError, match="unsafe_output_location|output_exists"):
        run_synthetic(idle_config, server)
    assert server.requests == []


def test_selected_service_profile_cannot_change_before_execution(idle_config: Path) -> None:
    """Keep cached declared timing consistent with the exact selected profile bytes.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
    """
    experiment = HTTPIdleExpiryAudit(idle_config)
    service = idle_config.parent / "service.yaml"
    settings = yaml.safe_load(service.read_text())
    settings["idle_timeout_seconds"] = 4
    service.write_text(yaml.safe_dump(settings))
    with pytest.raises(HTTPReplayError, match="service_configuration_changed"):
        experiment.run(httpx.MockTransport(SyntheticIdleService(VirtualClock())))


def test_cli_requires_explicit_opt_in(idle_config: Path) -> None:
    """Leave live audit requests disabled unless the operator supplies --run.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
    """
    with pytest.raises(SystemExit) as caught:
        main(["--config", str(idle_config)])
    assert caught.value.code == 2


class InvalidInitialClock:
    """Return an unsupported initial monotonic sample without any wait operation."""

    def __init__(self, value: Any) -> None:
        """Retain the deliberate invalid sample.

        Args:
            value (Any): Unsupported initial clock value.
        """
        self.value = value


    def __call__(self) -> Any:
        """Return the unsupported sample."""
        return self.value


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), 10 ** 400, None])
def test_invalid_initial_clock_prevents_network_requests(idle_config: Path, value: Any) -> None:
    """Reject invalid timing operations before readiness or output creation.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
        value (Any): Unsupported initial monotonic sample.
    """
    server = SyntheticIdleService(VirtualClock())
    with pytest.raises(HTTPReplayError, match="audit_clock_invalid"):
        HTTPIdleExpiryAudit(idle_config).run(httpx.MockTransport(server),
                                            clock=InvalidInitialClock(value))
    assert server.requests == []
    assert not HTTPIdleAuditConfig.load(idle_config).output_dir.exists()


class ServiceProfileChangingServer(SyntheticIdleService):
    """Change declared timing evidence after the last successful request."""

    def __init__(self, clock: VirtualClock, service_path: Path) -> None:
        """Retain the exact selected profile file for a controlled drift test.

        Args:
            clock (VirtualClock): Deterministic service and observer clock.
            service_path (Path): Selected local service configuration.
        """
        super().__init__(clock)
        self.service_path = service_path


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Alter the profile only after all HTTP case responses have passed.

        Args:
            request (httpx.Request): Mock-transport request.
        """
        response = super().__call__(request)
        if len(self.requests) == 7:
            self.service_path.write_text(self.service_path.read_text() + "\n")
        return response


def test_postcheck_drift_preserves_successful_http_cases(idle_config: Path) -> None:
    """Fail overall evidence without falsely marking the last successful HTTP response as failed.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
    """
    server = ServiceProfileChangingServer(VirtualClock(), idle_config.parent / "service.yaml")
    with pytest.raises(HTTPReplayError, match="service_configuration_changed") as caught:
        run_synthetic(idle_config, server)
    assert caught.value.report_path is not None
    report = json.loads(caught.value.report_path.read_text())
    assert report["failed_case"] == "source_integrity"
    assert report["completed_cases"] == 6 and all(case["passed"] for case in report["cases"])


def test_cpu_profile_is_required_without_querying_gpus(
    idle_config: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject an MPS-only expected bundle before any server request.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
        monkeypatch (pytest.MonkeyPatch): Scoped metadata replacement.
    """
    manifest = json.loads((idle_config.parent / "bundle/manifest.json").read_text())
    manifest["runtime"]["validated_device"] = "mps"
    monkeypatch.setattr(http_idle_expiry_audit, "inspect_bundle", Mock(return_value=manifest))
    server = SyntheticIdleService(VirtualClock())
    with pytest.raises(HTTPReplayError, match="audit_cpu_bundle_required"):
        run_synthetic(idle_config, server)
    assert server.requests == []


def test_invalid_service_yaml_has_a_sanitized_configuration_error(idle_config: Path) -> None:
    """Avoid exposing arbitrary YAML content through the public constructor error.

    Args:
        idle_config (Path): Synthetic local settings and execution guards.
    """
    (idle_config.parent / "service.yaml").write_text("!private-unknown-tag " + TOKEN)
    with pytest.raises(ValueError) as caught:
        HTTPIdleExpiryAudit(idle_config)
    assert str(caught.value) == "Idle audit service configuration is invalid"
    assert TOKEN not in str(caught.value)
