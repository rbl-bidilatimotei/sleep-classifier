import argparse
import json
import logging
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx2 as httpx
import yaml

from sleep_classifier.bundle_loader import inspect_bundle
from sleep_classifier.bundle_publication import publish_directory
from sleep_classifier.bundle_validation import sha256_bytes
from sleep_classifier.http_replay_validation import SessionReplyValidator
from sleep_classifier.http_transport import BoundedJSONTransport, HTTPReplayError
from sleep_classifier.service_config import ServiceConfig

LOGGER = logging.getLogger(__name__)
REPORT_SCHEMA_VERSION = "1.1.0"


def _configuration_bytes(path: Path) -> bytes:
    """Read bounded local configuration bytes without following linked path components.

    Args:
        path (Path): Selected local configuration file.
    """
    if any(part.is_symlink() for part in (path, *path.parents)) or not path.is_file():
        raise ValueError("Idle audit configuration must be an unlinked regular file")
    with path.open("rb") as source:
        data = source.read(65537)
    if len(data) > 65536:
        raise ValueError("Idle audit configuration exceeds its byte limit")
    return data


@dataclass(frozen=True)
class HTTPIdleAuditConfig:
    """Select one dedicated short-idle service and one fresh evidence destination."""

    base_url: str
    bundle_dir: Path
    service_config: Path
    output_dir: Path
    request_timeout_seconds: float
    max_response_bytes: int
    session_id: str

    @classmethod
    def load(cls, path: Path) -> "HTTPIdleAuditConfig":
        """Validate exact audit settings while preserving local path components.

        Args:
            path (Path): YAML file with paths relative to its own directory.
        """
        path = path.absolute()
        try:
            settings = yaml.safe_load(_configuration_bytes(path).decode("utf-8"))
        except (yaml.YAMLError, UnicodeError):
            raise ValueError("Idle audit configuration is invalid") from None
        if type(settings) is not dict or settings.keys() != cls.__dataclass_fields__.keys():
            raise ValueError("Idle audit configuration requires exactly the documented settings")
        BoundedJSONTransport.validate_origin(settings["base_url"])
        timeout = settings["request_timeout_seconds"]
        if type(timeout) not in (int, float) or not 0 < timeout <= 60 or not math.isfinite(timeout):
            raise ValueError("Idle audit timeout must be finite and between zero and sixty")
        bound = settings["max_response_bytes"]
        if type(bound) is not int or not 0 < bound <= 1048576:
            raise ValueError("Idle audit response bound must be an integer from 1 to 1048576")
        identifier = settings["session_id"]
        if type(identifier) is not str or re.fullmatch(r"[A-Za-z0-9_-]{1,100}", identifier) is None:
            raise ValueError("Idle audit session_id requires 1 to 100 safe ASCII characters")
        for name in ("bundle_dir", "service_config", "output_dir"):
            if type(settings[name]) is not str or not settings[name].strip():
                raise ValueError("Idle audit paths must be nonempty strings")
            settings[name] = path.parent / settings[name]
        settings["base_url"] = settings["base_url"].rstrip("/")
        return cls(**settings)


class _AuditClock:
    """Check monotonic observations and perform only one bounded sleep per deadline."""

    def __init__(self, clock: Callable[[], float], sleep: Callable[[float], None]) -> None:
        """Retain injected timing operations without observing or waiting yet.

        Args:
            clock (Callable[[], float]): Monotonic time source.
            sleep (Callable[[float], None]): Bounded wait operation.
        """
        self.clock = clock
        self.sleep = sleep
        self.last: float | None = None
        self.waited_seconds = 0.0


    def now(self) -> float:
        """Reject nonfinite, nonnumeric, or backward clock observations."""
        try:
            value = self.clock()
            valid = type(value) in (int, float) and math.isfinite(value)
        except Exception:
            raise HTTPReplayError("audit_clock_invalid") from None
        if not valid or (self.last is not None and value < self.last):
            raise HTTPReplayError("audit_clock_invalid")
        self.last = float(value)
        return self.last


    def wait_until(self, deadline: float) -> None:
        """Wait once for a finite deadline, then reject an incomplete or invalid sleep.

        Args:
            deadline (float): Monotonic target established from the accepted start response.
        """
        before = self.now()
        remaining = deadline - before
        if remaining <= 0:
            return
        if not math.isfinite(remaining) or remaining > 12:
            raise HTTPReplayError("audit_wait_bound_exceeded")
        LOGGER.info("Waiting %.3f seconds for the planned idle boundary", remaining)
        self.sleep(remaining)
        after = self.now()
        self.waited_seconds += after - before
        if after < deadline:
            raise HTTPReplayError("audit_sleep_incomplete")


class _IdleProbe:
    """Observe sequential expiry behavior within a measured, declared-timeout window."""

    def __init__(
        self, transport: BoundedJSONTransport, manifest: dict[str, Any], session_id: str,
        timeout: float, clock: _AuditClock,
    ) -> None:
        """Bind fixed probe inputs and initialize token-free evidence.

        Args:
            transport (BoundedJSONTransport): Ready caller-owned bounded connection.
            manifest (dict[str, Any]): File-verified expected CPU bundle metadata.
            session_id (str): Safe synthetic session identity.
            timeout (float): Declared short idle timeout from the selected service configuration.
            clock (_AuditClock): Validated monotonic timing operations.
        """
        self.transport, self.manifest = transport, manifest
        self.session_id, self.timeout, self.clock = session_id, timeout, clock
        self.request_count = 1
        self.cases: list[dict[str, Any]] = []
        self.current_case: str | None = None
        self.integrity: dict[str, Any] | None = None
        self.origin: float | None = None
        self.timing: dict[str, Any] = {
            "declared_idle_timeout_seconds": timeout,
            "planned_probe_offset_seconds": timeout / 3,
            "planned_readiness_offset_seconds": 7 * timeout / 6,
            "wrong_owner_request_start_seconds": None,
            "wrong_owner_response_end_seconds": None,
            "post_idle_readiness_request_start_seconds": None,
            "post_idle_readiness_response_end_seconds": None,
            "expired_owner_request_start_seconds": None,
            "expired_owner_response_end_seconds": None,
            "earliest_possible_refreshed_deadline_seconds": None,
            "observed_wait_seconds": 0.0,
            "readiness_window_valid": False,
            "expiry_response_window_valid": False,
            "timing_window_valid": False,
        }


    @staticmethod
    def _events(session_id: str) -> list[dict[str, Any]]:
        """Construct a zero-duration session without sensor observations.

        Args:
            session_id (str): Safe synthetic owner identity.
        """
        return [{"schema_version": "1.0.0", "type": "start", "session_id": session_id,
                 "participant_id": session_id, "session_start_seconds": 0},
                {"schema_version": "1.0.0", "type": "finish", "session_end_seconds": 0}]


    def execute(self) -> None:
        """Check rejected-request nonrefresh, expired ownership, and a fresh completed session."""
        events = self._events(self.session_id)
        validator = SessionReplyValidator(self.manifest, events)
        reply = self._request("start", "POST", 0, None, events[0], 200)
        validator.accept(events[0], 0, reply)
        token = validator.token
        assert token is not None
        self.current_case = "start_timing"
        self.origin = self.clock.now()
        LOGGER.info("Owner accepted; starting bounded idle observation")
        self._observe_idle_window(events[1], token)
        self._check_expired_owner(events[1], token)
        self._recovery_session()


    def _observe_idle_window(self, finish: dict[str, Any], token: str) -> None:
        """Challenge ownership before expiry and require a useful post-idle observation window.

        Args:
            finish (dict[str, Any]): Fixed zero-duration finish event.
            token (str): Current ownership credential retained only in memory.
        """
        assert self.origin is not None
        self.current_case = "probe_wait"
        self.clock.wait_until(self.origin + self.timeout / 3)
        wrong_token = "audit-invalid" if token != "audit-invalid" else "audit-invalid-other"
        before = self.clock.now()
        self.timing["wrong_owner_request_start_seconds"] = before - self.origin
        self.timing["earliest_possible_refreshed_deadline_seconds"] = (
            before - self.origin + self.timeout
        )
        self._request("wrong_owner_rejected_during_idle", "POST", 1, wrong_token, finish, 403,
                      {"error": "invalid_owner"})
        self.current_case = "probe_timing"
        after = self.clock.now()
        self.timing["wrong_owner_response_end_seconds"] = after - self.origin
        self.current_case = "timing_window"
        if after >= self.origin + self.timeout:
            raise HTTPReplayError("timing_window_missed")

        self.current_case = "expiry_wait"
        self.clock.wait_until(self.origin + 7 * self.timeout / 6)
        ready_start = self.clock.now()
        self.timing["post_idle_readiness_request_start_seconds"] = ready_start - self.origin
        self._request("post_idle_readiness", "GET", None, None, None, 200,
                      {"ready": True, "reason": None})
        self.current_case = "readiness_timing"
        ready_end = self.clock.now()
        self.timing["post_idle_readiness_response_end_seconds"] = ready_end - self.origin
        self.current_case = "timing_window"
        if ready_start < self.origin + self.timeout or ready_end >= before + self.timeout:
            raise HTTPReplayError("timing_window_missed")
        self.timing["readiness_window_valid"] = True


    def _check_expired_owner(self, finish: dict[str, Any], token: str) -> None:
        """Require the decisive old-owner response before any possible refreshed deadline.

        Args:
            finish (dict[str, Any]): Fixed zero-duration finish event.
            token (str): Original owner credential held only in memory.
        """
        assert self.origin is not None
        deadline = self.timing["earliest_possible_refreshed_deadline_seconds"]
        self.current_case = "expiry_response_window"
        started = self.clock.now() - self.origin
        self.timing["expired_owner_request_start_seconds"] = started
        if started >= deadline:
            raise HTTPReplayError("timing_window_missed")
        self._request("expired_owner_rejected", "POST", 1, token, finish, 409,
                      {"error": "no_active_session"})
        self.timing["expired_owner_response_end_seconds"] = self.clock.now() - self.origin
        self.current_case = "expiry_response_window"
        if self.timing["expired_owner_response_end_seconds"] >= deadline:
            raise HTTPReplayError("timing_window_missed")
        self.timing["expiry_response_window_valid"] = True
        self.timing["timing_window_valid"] = self.timing["readiness_window_valid"]


    def _recovery_session(self) -> None:
        """Validate a fresh zero-duration owner after the earlier owner is rejected."""
        events = self._events(self.session_id + "-recovery")
        validator = SessionReplyValidator(self.manifest, events)
        reply = self._request("recovery_start", "POST", 0, None, events[0], 200)
        validator.accept(events[0], 0, reply)
        reply = self._request("recovery_finish", "POST", 1, validator.token, events[1], 200)
        validator.accept(events[1], 1, reply)
        integrity = validator.finish()["integrity"]
        if (integrity["weights_unchanged"] is not True
                or integrity["evaluation_mode"] is not True
                or integrity["gradients_created"] is not False):
            raise HTTPReplayError("audit_integrity_invalid")
        self.integrity = integrity


    def _request(
        self, name: str, method: str, sequence: int | None, token: str | None,
        event: dict[str, Any] | None, expected_status: int,
        expected_payload: dict[str, Any] | None = None,
    ) -> Any:
        """Record one fixed request without retrying or retaining arbitrary response values.

        Args:
            name (str): Fixed evidence case name.
            method (str): Planned HTTP operation.
            sequence (int | None): Owner sequence, absent for readiness.
            token (str | None): In-memory credential, omitted for start or readiness.
            event (dict[str, Any] | None): Fixed event body, absent for readiness.
            expected_status (int): Required HTTP status.
            expected_payload (dict[str, Any] | None): Exact planned readiness or error body.
        """
        if self.request_count >= 7:
            raise HTTPReplayError("audit_request_bound_exceeded")
        self.current_case = name
        evidence: dict[str, Any] = {"name": name, "expected_status": expected_status,
                                    "actual_status": None, "passed": False}
        self.cases.append(evidence)
        headers = {"Content-Type": "application/json"}
        if sequence is not None:
            headers["X-Event-Sequence"] = str(sequence)
        if token is not None:
            headers["X-Session-Token"] = token
        self.request_count += 1
        path = "/readyz" if method == "GET" else "/v1/events"
        LOGGER.info("Idle audit case=%s expected_status=%d", name, expected_status)
        status, payload = self.transport.request(method, path, event, headers)
        evidence["actual_status"] = status
        payload_matches = expected_payload is None or (
            type(payload) is dict and payload == expected_payload
            and all(type(payload[key]) is type(value) for key, value in expected_payload.items())
        )
        if status != expected_status or not payload_matches:
            raise HTTPReplayError("audit_case_mismatch")
        evidence["passed"] = True
        return payload


class HTTPIdleExpiryAudit:
    """Publish bounded observed expiry behavior without changing the model or server contract."""

    def __init__(self, config_path: Path) -> None:
        """Load declared local settings without restoring a model or contacting a service.

        Args:
            config_path (Path): Operator-selected audit YAML.
        """
        self.config_path = config_path.absolute()
        self.settings = HTTPIdleAuditConfig.load(self.config_path)
        self._service_bytes = _configuration_bytes(self.settings.service_config)
        try:
            self.service_settings = ServiceConfig.load(self.settings.service_config)
        except (ValueError, OSError, TypeError, UnicodeError, yaml.YAMLError):
            raise ValueError("Idle audit service configuration is invalid") from None
        timeout = self.service_settings.idle_timeout_seconds
        if not 1 <= timeout <= 10 or self.service_settings.bundle_dir is None:
            raise ValueError("Idle audit requires a bundle and a 1 to 10 second idle timeout")


    def run(
        self, transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Path:
        """Run seven planned requests with bounded waits and no failure cleanup or retries.

        Args:
            transport (httpx.BaseTransport | None): Optional synthetic transport supplied by tests.
            clock (Callable[[], float]): Monotonic time source.
            sleep (Callable[[float], None]): Bounded wait operation.
        """
        if not callable(clock) or not callable(sleep):
            raise ValueError("Idle audit timing operations must be callable")
        manifest, digest, service_digest = self._preflight()
        timer = _AuditClock(clock, sleep)
        timer.now()
        with httpx.Client(base_url=self.settings.base_url,
                          timeout=self.settings.request_timeout_seconds, trust_env=False,
                          follow_redirects=False, headers={"Accept-Encoding": "identity"},
                          transport=transport) as client:
            bounded = BoundedJSONTransport(client, self.settings.max_response_bytes)
            status, readiness = bounded.request("GET", "/readyz")
            if (status != 200 or type(readiness) is not dict
                    or readiness.keys() != {"ready", "reason"}
                    or readiness["ready"] is not True or readiness["reason"] is not None):
                raise HTTPReplayError("audit_service_not_ready")
            LOGGER.info("Dedicated service ready; declared idle timeout=%.3fs; max_requests=7",
                        self.service_settings.idle_timeout_seconds)
            return self._publish(bounded, manifest, digest, service_digest, timer)


    def _preflight(self) -> tuple[dict[str, Any], str, str]:
        """Reject existing output and unsafe settings before the first network request."""
        output = self.settings.output_dir
        if output.exists() or output.is_symlink():
            raise HTTPReplayError("output_exists")
        if any(part.is_symlink() for part in (output, *output.parents)):
            raise HTTPReplayError("unsafe_output_location")
        destination = output.resolve()
        for source in (self.settings.bundle_dir, self.config_path, self.settings.service_config):
            protected = source.resolve()
            if destination.is_relative_to(protected) or protected.is_relative_to(destination):
                raise HTTPReplayError("unsafe_output_location")
        try:
            manifest = inspect_bundle(self.settings.bundle_dir)
            digest = sha256_bytes((self.settings.bundle_dir / "manifest.json").read_bytes())
            service_bytes = _configuration_bytes(self.settings.service_config)
        except (ValueError, OSError):
            raise HTTPReplayError("expected_bundle_invalid") from None
        if manifest["runtime"]["validated_device"] != "cpu":
            raise HTTPReplayError("audit_cpu_bundle_required")
        if service_bytes != self._service_bytes:
            raise HTTPReplayError("service_configuration_changed")
        return manifest, digest, sha256_bytes(service_bytes)


    def _publish(
        self, transport: BoundedJSONTransport, manifest: dict[str, Any], digest: str,
        service_digest: str, timer: _AuditClock,
    ) -> Path:
        """Publish either completed or interrupted evidence without exception cleanup requests.

        Args:
            transport (BoundedJSONTransport): Ready bounded HTTP connection.
            manifest (dict[str, Any]): File-verified expected CPU bundle metadata.
            digest (str): Original exact manifest hash.
            service_digest (str): Original declared service configuration digest.
            timer (_AuditClock): Validated monotonic timing operations.
        """
        probe = _IdleProbe(transport, manifest, self.settings.session_id,
                           float(self.service_settings.idle_timeout_seconds), timer)
        failure = None
        self.settings.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".http-idle-", dir=self.settings.output_dir.parent) as tmp:
            try:
                probe.execute()
                probe.current_case = "source_integrity"
                if (inspect_bundle(self.settings.bundle_dir) != manifest
                        or sha256_bytes((self.settings.bundle_dir / "manifest.json").read_bytes())
                        != digest):
                    raise HTTPReplayError("expected_bundle_changed")
                if _configuration_bytes(self.settings.service_config) != self._service_bytes:
                    raise HTTPReplayError("service_configuration_changed")
            except HTTPReplayError as error:
                failure = error.code
            except Exception:
                failure = "audit_protocol_invalid"
            if failure and probe.cases and probe.cases[-1]["name"] == probe.current_case:
                probe.cases[-1]["passed"] = False
            probe.timing["observed_wait_seconds"] = timer.waited_seconds
            report = self._report(probe, manifest, digest, service_digest, failure)
            (Path(tmp) / "report.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
            )
            publish_directory(Path(tmp), self.settings.output_dir)
        result = self.settings.output_dir / "report.json"
        if failure is not None:
            raise HTTPReplayError(failure, result)
        return result


    @staticmethod
    def _report(
        probe: _IdleProbe, manifest: dict[str, Any], digest: str,
        service_digest: str, failure: str | None,
    ) -> dict[str, Any]:
        """Describe observed cases and timing without credentials or absolute clock values.

        Args:
            probe (_IdleProbe): Completed or interrupted fixed request sequence.
            manifest (dict[str, Any]): Expected local bundle metadata.
            digest (str): Exact expected manifest-file digest.
            service_digest (str): Exact local service-configuration digest.
            failure (str | None): Stable sanitized failure identifier.
        """
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "status": "passed" if failure is None else "failed",
            "expected_manifest_sha256": digest, "bundle_id": manifest["bundle_id"],
            "checkpoint_sha256": manifest["files"]["checkpoint"]["sha256"],
            "expected_runtime": manifest["runtime"],
            "identity_scope": "advertised_bundle_and_checkpoint_only",
            "service_config_sha256": service_digest,
            "service_configuration_scope": "declared_local_configuration_only",
            "cases": probe.cases, "request_count": probe.request_count, "maximum_requests": 7,
            "completed_cases": sum(case["passed"] for case in probe.cases),
            "failure_code": failure, "failed_case": probe.current_case if failure else None,
            "timing": probe.timing, "server_reported_integrity": probe.integrity,
            "automatic_retries": 0, "automatic_cleanup_requests": 0,
            "sensor_events_submitted": 0, "prediction_epochs_requested": 0,
            "scope": "observed_expiry_under_declared_timeout",
        }


def main(argv: list[str] | None = None) -> None:
    """Run one explicitly enabled short-idle audit with sanitized logging.

    Args:
        argv (list[str] | None): Optional arguments, defaulting to process arguments.
    """
    parser = argparse.ArgumentParser(description="Audit bounded HTTP session idle expiry")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", action="store_true", required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        report = HTTPIdleExpiryAudit(args.config).run()
    except HTTPReplayError as error:
        LOGGER.error("Idle audit failed: %s; retained report: %s", error.code, error.report_path)
        raise SystemExit(1) from None
    except (ValueError, OSError):
        LOGGER.error("Idle audit configuration or local evidence is invalid")
        raise SystemExit(1) from None
    LOGGER.info("Idle-expiry audit report saved: %s", report)


if __name__ == "__main__":
    main()
