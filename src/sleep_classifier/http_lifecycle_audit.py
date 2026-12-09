import argparse
import json
import logging
import math
import re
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

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class HTTPServiceAuditConfig:
    """Resolve one explicit lifecycle audit without arbitrary probe configuration."""

    base_url: str
    bundle_dir: Path
    output_dir: Path
    request_timeout_seconds: float
    max_response_bytes: int
    session_id: str

    @classmethod
    def load(cls, path: Path) -> "HTTPServiceAuditConfig":
        """Read exact supported settings and preserve bundle path components.

        Args:
            path (Path): Audit YAML with paths relative to its directory.
        """
        path = path.resolve()
        try:
            settings = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (yaml.YAMLError, UnicodeError):
            raise ValueError("Lifecycle audit config is invalid") from None
        if type(settings) is not dict or settings.keys() != cls.__dataclass_fields__.keys():
            raise ValueError("Lifecycle audit config requires exactly the documented settings")
        BoundedJSONTransport.validate_origin(settings["base_url"])
        timeout = settings["request_timeout_seconds"]
        if type(timeout) not in (int, float) or not 0 < timeout <= 60 or not math.isfinite(timeout):
            raise ValueError("Lifecycle audit timeout must be finite and between zero and sixty")
        bound = settings["max_response_bytes"]
        if type(bound) is not int or not 0 < bound <= 1048576:
            raise ValueError("Lifecycle audit response bound must be between one and one mebibyte")
        identifier = settings["session_id"]
        if type(identifier) is not str or re.fullmatch(r"[A-Za-z0-9_-]{1,100}", identifier) is None:
            raise ValueError("Lifecycle audit session_id requires 1 to 100 safe ASCII characters")
        for name in ("bundle_dir", "output_dir"):
            if type(settings[name]) is not str or not settings[name].strip():
                raise ValueError("Lifecycle audit paths must be nonempty strings")
            settings[name] = path.parent / settings[name]
        settings["base_url"] = settings["base_url"].rstrip("/")
        return cls(**settings)


class _LifecycleProbe:
    """Execute a fixed bounded sequence while retaining no ownership credentials in evidence."""

    def __init__(
        self, transport: BoundedJSONTransport, manifest: dict[str, Any], session_id: str,
    ) -> None:
        """Bind the ready transport and immutable expected identity.

        Args:
            transport (BoundedJSONTransport): Caller-owned bounded HTTP transport.
            manifest (dict[str, Any]): File-verified expected bundle metadata.
            session_id (str): Safe synthetic session identifier.
        """
        self.transport = transport
        self.manifest = manifest
        self.session_id = session_id
        self.cases: list[dict[str, Any]] = []
        self.request_count = 1
        self.current_case: str | None = None
        self.integrity: dict[str, Any] | None = None
        self.cancelled = False


    @staticmethod
    def _events(session_id: str) -> list[dict[str, Any]]:
        """Build a zero-duration synthetic session without any sensor observations.

        Args:
            session_id (str): Safe identity for the synthetic owner.
        """
        return [{"schema_version": "1.0.0", "type": "start", "session_id": session_id,
                 "participant_id": session_id, "session_start_seconds": 0},
                {"schema_version": "1.0.0", "type": "finish", "session_end_seconds": 0}]


    def execute(self) -> None:
        """Check rejected mutations, explicit owner cancellation, and a fresh completed session."""
        events = self._events(self.session_id)
        validator = SessionReplyValidator(self.manifest, events)
        reply = self._request("start", "POST", 0, None, events[0], 200)
        validator.accept(events[0], 0, reply)
        token = validator.token
        assert token is not None
        wrong_token = "audit-invalid" if token != "audit-invalid" else "audit-invalid-other"

        self._negative_probes(events, token, wrong_token)
        self._request("owner_cancel", "DELETE", 1, token, None, 200, {"status": "cancelled"})
        self.cancelled = True
        self._request("former_owner_rejected", "POST", 1, token, events[1], 409,
                      {"error": "no_active_session"})
        self._recovery_session()


    def _negative_probes(
        self, events: list[dict[str, Any]], token: str, wrong_token: str,
    ) -> None:
        """Require every planned rejected mutation to preserve the owner's next sequence.

        Args:
            events (list[dict[str, Any]]): Fixed zero-duration session events.
            token (str): Current ownership credential retained only in memory.
            wrong_token (str): Distinct invalid ownership credential.
        """
        self._request("competing_start_rejected", "POST", 0, None, events[0], 409,
                      {"error": "session_active"})
        self._request("wrong_owner_finish_rejected", "POST", 1, wrong_token, events[1], 403,
                      {"error": "invalid_owner"})
        self._request("future_sequence_rejected", "POST", 2, token, events[1], 409,
                      {"error": "sequence_conflict"})
        self._request("stale_sequence_rejected", "POST", 0, token, events[1], 409,
                      {"error": "sequence_conflict"})
        self._request("wrong_owner_cancel_rejected", "DELETE", 1, wrong_token, None, 403,
                      {"error": "invalid_owner"})
        self._request("future_cancel_sequence_rejected", "DELETE", 2, token, None, 409,
                      {"error": "sequence_conflict"})


    def _recovery_session(self) -> None:
        """Require a new owner to start and finish cleanly after the planned cancellation."""
        events = self._events(self.session_id + "-recovery")
        validator = SessionReplyValidator(self.manifest, events)
        reply = self._request("recovery_start", "POST", 0, None, events[0], 200)
        validator.accept(events[0], 0, reply)
        reply = self._request("recovery_finish", "POST", 1, validator.token, events[1], 200)
        validator.accept(events[1], 1, reply)
        summary = validator.finish()
        integrity = summary["integrity"]
        if (integrity["weights_unchanged"] is not True
                or integrity["evaluation_mode"] is not True
                or integrity["gradients_created"] is not False):
            raise HTTPReplayError("audit_integrity_invalid")
        self.integrity = integrity


    def _request(
        self, name: str, method: str, sequence: int, token: str | None,
        event: dict[str, Any] | None, expected_status: int,
        expected_payload: dict[str, str] | None = None,
    ) -> Any:
        """Record only fixed case names and status checks around one nonretrying request.

        Args:
            name (str): Fixed case identifier.
            method (str): Planned POST or DELETE operation.
            sequence (int): Planned owner sequence.
            token (str | None): In-memory credential, omitted for start.
            event (dict[str, Any] | None): Planned zero-duration event, absent for cancellation.
            expected_status (int): Required HTTP status.
            expected_payload (dict[str, str] | None): Exact planned error or cancellation body.
        """
        if self.request_count >= 12:
            raise HTTPReplayError("audit_request_bound_exceeded")
        self.current_case = name
        evidence: dict[str, Any] = {
            "name": name, "expected_status": expected_status,
            "actual_status": None, "passed": False,
        }
        self.cases.append(evidence)
        headers = {"Content-Type": "application/json", "X-Event-Sequence": str(sequence)}
        if token is not None:
            headers["X-Session-Token"] = token
        self.request_count += 1
        path = "/v1/session" if method == "DELETE" else "/v1/events"
        status, payload = self.transport.request(method, path, event, headers)
        evidence["actual_status"] = status
        if (status != expected_status
                or (expected_payload is not None and payload != expected_payload)):
            raise HTTPReplayError("audit_case_mismatch")
        evidence["passed"] = True
        return payload


class HTTPServiceLifecycleAudit:
    """Publish bounded token-free lifecycle evidence against one expected frozen service."""

    def __init__(self, config_path: Path) -> None:
        """Load settings before model inspection or network access.

        Args:
            config_path (Path): Operator-selected audit YAML.
        """
        self.config_path = config_path.resolve()
        self.settings = HTTPServiceAuditConfig.load(self.config_path)


    def run(self, transport: httpx.BaseTransport | None = None) -> Path:
        """Audit the ready service once and retain failure evidence without cleanup requests.

        Args:
            transport (httpx.BaseTransport | None): Optional synthetic transport supplied by tests.
        """
        manifest, digest = self._preflight()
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
            return self._publish_audit(bounded, manifest, digest)


    def _preflight(self) -> tuple[dict[str, Any], str]:
        """Reject existing output and unsafe destinations before contacting the service."""
        output = self.settings.output_dir
        if output.exists() or output.is_symlink():
            raise HTTPReplayError("output_exists")
        destination, bundle = output.resolve(), self.settings.bundle_dir.resolve()
        if (destination.is_relative_to(bundle) or bundle.is_relative_to(destination)
                or self.config_path.is_relative_to(destination)):
            raise HTTPReplayError("unsafe_output_location")
        try:
            manifest = inspect_bundle(self.settings.bundle_dir)
            digest = sha256_bytes((self.settings.bundle_dir / "manifest.json").read_bytes())
        except (ValueError, OSError):
            raise HTTPReplayError("expected_bundle_invalid") from None
        return manifest, digest


    def _publish_audit(
        self, transport: BoundedJSONTransport, manifest: dict[str, Any], digest: str,
    ) -> Path:
        """Retain completed or failed probes in an exclusively published evidence directory.

        Args:
            transport (BoundedJSONTransport): Ready bounded HTTP connection.
            manifest (dict[str, Any]): Preflight-verified expected bundle metadata.
            digest (str): Original exact manifest hash.
        """
        probe = _LifecycleProbe(transport, manifest, self.settings.session_id)
        failure = None
        self.settings.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(
            prefix=".http-lifecycle-", dir=self.settings.output_dir.parent,
        ) as tmp:
            try:
                probe.execute()
                probe.current_case = "bundle_integrity"
                if (inspect_bundle(self.settings.bundle_dir) != manifest
                        or sha256_bytes((self.settings.bundle_dir / "manifest.json").read_bytes())
                        != digest):
                    raise HTTPReplayError("expected_bundle_changed")
            except HTTPReplayError as error:
                failure = error.code
            except Exception:
                failure = "audit_protocol_invalid"
            if failure and probe.cases and probe.cases[-1]["name"] == probe.current_case:
                probe.cases[-1]["passed"] = False
            report = self._report(probe, manifest, digest, failure)
            (Path(tmp) / "report.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
            )
            publish_directory(Path(tmp), self.settings.output_dir)
        report_path = self.settings.output_dir / "report.json"
        if failure is not None:
            raise HTTPReplayError(failure, report_path)
        return report_path


    def _report(
        self, probe: _LifecycleProbe, manifest: dict[str, Any], digest: str, failure: str | None,
    ) -> dict[str, Any]:
        """Describe planned status evidence and server claims without tokens or payloads.

        Args:
            probe (_LifecycleProbe): Completed or interrupted fixed request sequence.
            manifest (dict[str, Any]): Expected bundle observed locally.
            digest (str): Original expected manifest-file hash.
            failure (str | None): Stable sanitized failure identifier.
        """
        return {
            "schema_version": "1.0.0", "status": "passed" if failure is None else "failed",
            "expected_manifest_sha256": digest, "bundle_id": manifest["bundle_id"],
            "checkpoint_sha256": manifest["files"]["checkpoint"]["sha256"],
            "expected_runtime": manifest["runtime"],
            "identity_scope": "advertised_bundle_and_checkpoint_only",
            "cases": probe.cases, "request_count": probe.request_count, "maximum_requests": 12,
            "completed_cases": sum(case["passed"] for case in probe.cases),
            "failure_code": failure, "failed_case": probe.current_case if failure else None,
            "server_reported_integrity": probe.integrity, "automatic_retries": 0,
            "planned_owner_cancellation_passed": probe.cancelled, "automatic_cleanup_requests": 0,
            "sensor_events_submitted": 0, "prediction_epochs_requested": 0,
        }


def main(argv: list[str] | None = None) -> None:
    """Run the explicitly enabled lifecycle audit with sanitized operational logging.

    Args:
        argv (list[str] | None): Optional arguments, defaulting to process arguments.
    """
    parser = argparse.ArgumentParser(description="Audit bounded HTTP session lifecycle behavior")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", action="store_true", required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        report = HTTPServiceLifecycleAudit(args.config).run()
    except HTTPReplayError as error:
        LOGGER.error("Lifecycle audit failed: %s; retained report: %s",
                     error.code, error.report_path)
        raise SystemExit(1) from None
    except (ValueError, OSError):
        LOGGER.error("Lifecycle audit configuration or local evidence is invalid")
        raise SystemExit(1) from None
    LOGGER.info("Lifecycle audit report saved: %s", report)


if __name__ == "__main__":
    main()
