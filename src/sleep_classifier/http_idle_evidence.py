import math
import re
from itertools import islice
from pathlib import Path
from typing import Any

import yaml

from sleep_classifier.bundle_loader import inspect_bundle
from sleep_classifier.bundle_validation import sha256_bytes, strict_json_loads
from sleep_classifier.http_idle_expiry_audit import HTTPIdleAuditConfig
from sleep_classifier.idle_response_window import IdleResponseWindowEvidence
from sleep_classifier.service_config import ServiceConfig

_ERROR = "Saved idle evidence is invalid or incompatible"
_REPORT_FIELDS = frozenset({
    "schema_version", "status", "expected_manifest_sha256", "bundle_id", "checkpoint_sha256",
    "expected_runtime", "identity_scope", "service_config_sha256", "service_configuration_scope",
    "cases", "request_count", "maximum_requests", "completed_cases", "failure_code", "failed_case",
    "timing", "server_reported_integrity", "automatic_retries", "automatic_cleanup_requests",
    "sensor_events_submitted", "prediction_epochs_requested", "scope",
})
_TIMING_FIELDS = frozenset({
    "declared_idle_timeout_seconds", "planned_probe_offset_seconds",
    "planned_readiness_offset_seconds", "wrong_owner_request_start_seconds",
    "wrong_owner_response_end_seconds", "post_idle_readiness_request_start_seconds",
    "post_idle_readiness_response_end_seconds", "expired_owner_request_start_seconds",
    "expired_owner_response_end_seconds", "earliest_possible_refreshed_deadline_seconds",
    "observed_wait_seconds", "readiness_window_valid", "expiry_response_window_valid",
    "timing_window_valid",
})
_EXPECTED_CASES = (
    ("start", 200), ("wrong_owner_rejected_during_idle", 403), ("post_idle_readiness", 200),
    ("expired_owner_rejected", 409), ("recovery_start", 200), ("recovery_finish", 200),
)


def _reject_symlinks(path: Path) -> None:
    """Reject linked path components before reading selected local evidence.

    Args:
        path (Path): Selected path with its original components preserved.
    """
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError(_ERROR)


def _bounded_bytes(path: Path, limit: int = 65536) -> bytes:
    """Read an unlinked regular file without exceeding its explicit byte bound.

    Args:
        path (Path): Local evidence or configuration file.
        limit (int): Maximum accepted byte count.
    """
    _reject_symlinks(path)
    if not path.is_file():
        raise ValueError(_ERROR)
    with path.open("rb") as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise ValueError(_ERROR)
    return data


class HTTPIdleEvidence:
    """Verify saved idle-audit claims without contacting or restoring their service."""

    def __init__(self, config_path: Path) -> None:
        """Bind bounded local settings and pin the selected declared configuration bytes.

        Args:
            config_path (Path): Existing idle-audit YAML selecting bundle and saved evidence.
        """
        self.config_path = config_path.absolute()
        try:
            self._config_bytes = _bounded_bytes(self.config_path)
            self.settings = HTTPIdleAuditConfig.load(self.config_path)
            self._validate_config_selection()
            self._service_bytes = _bounded_bytes(self.settings.service_config)
            self.service_settings = ServiceConfig.load(self.settings.service_config)
            self._validate_service_selection()
            timeout = self.service_settings.idle_timeout_seconds
            if (type(timeout) not in (int, float) or not math.isfinite(timeout)
                    or not 1 <= timeout <= 10 or self.service_settings.bundle_dir is None):
                raise ValueError(_ERROR)
            self._assert_configurations_unchanged()
        except (ValueError, OSError, TypeError, KeyError, OverflowError, RecursionError,
                yaml.YAMLError):
            raise ValueError(_ERROR) from None


    def _validate_config_selection(self) -> None:
        """Bind parsed paths and transport values to the exact captured configuration bytes."""
        values = yaml.safe_load(self._config_bytes.decode("utf-8"))
        if (type(self.settings) is not HTTPIdleAuditConfig or type(values) is not dict
                or set(values) != set(HTTPIdleAuditConfig.__dataclass_fields__)):
            raise ValueError(_ERROR)
        for name, value in values.items():
            selected = getattr(self.settings, name)
            if name in {"bundle_dir", "service_config", "output_dir"}:
                if type(value) is not str or selected != self.config_path.parent / value:
                    raise ValueError(_ERROR)
            elif name == "base_url":
                if type(value) is not str or selected != value.rstrip("/"):
                    raise ValueError(_ERROR)
            elif type(selected) is not type(value) or selected != value:
                raise ValueError(_ERROR)


    def _validate_service_selection(self) -> None:
        """Bind parsed service values to the captured declaration before trusting its hash."""
        values = yaml.safe_load(self._service_bytes.decode("utf-8"))
        if (type(self.service_settings) is not ServiceConfig or type(values) is not dict
                or set(values) != set(ServiceConfig.__dataclass_fields__)):
            raise ValueError(_ERROR)
        for name, value in values.items():
            selected = getattr(self.service_settings, name)
            if name == "bundle_dir":
                parent = self.settings.service_config.resolve().parent
                if type(value) is not str or selected != parent / value:
                    raise ValueError(_ERROR)
            elif type(selected) is not type(value) or selected != value:
                raise ValueError(_ERROR)


    def verify(self) -> dict[str, Any]:
        """Return original successful claims after checking bounded files and complete timing."""
        try:
            self._assert_configurations_unchanged()
            report = self._read_report()
            manifest_path = self.settings.bundle_dir / "manifest.json"
            manifest_bytes = _bounded_bytes(manifest_path, 1048576)
            manifest = inspect_bundle(self.settings.bundle_dir)
            self._validate_identity(report, manifest, sha256_bytes(manifest_bytes))
            self._validate_counts(report)
            self._validate_cases(report["cases"])
            self._validate_timing(report)
            self._validate_integrity(report["server_reported_integrity"])
            self._assert_configurations_unchanged()
            if (_bounded_bytes(manifest_path, 1048576) != manifest_bytes
                    or inspect_bundle(self.settings.bundle_dir) != manifest):
                raise ValueError(_ERROR)
            return report
        except (ValueError, OSError, TypeError, KeyError, OverflowError, RecursionError,
                yaml.YAMLError):
            raise ValueError(_ERROR) from None


    def _assert_configurations_unchanged(self) -> None:
        """Reject stale selections or configuration changes during verification."""
        if (_bounded_bytes(self.config_path) != self._config_bytes
                or _bounded_bytes(self.settings.service_config) != self._service_bytes):
            raise ValueError(_ERROR)


    def _read_report(self) -> dict[str, Any]:
        """Read exactly one bounded strict report without accepting extra directory contents."""
        directory = self.settings.output_dir
        for path in (directory, self.settings.bundle_dir):
            _reject_symlinks(path)
        if (not directory.is_dir()
                or {path.name for path in islice(directory.iterdir(), 2)} != {"report.json"}):
            raise ValueError(_ERROR)
        report = strict_json_loads(_bounded_bytes(directory / "report.json").decode("utf-8"))
        if type(report) is not dict or set(report) != _REPORT_FIELDS:
            raise ValueError(_ERROR)
        return report


    def _validate_identity(
        self, report: dict[str, Any], manifest: dict[str, Any], manifest_digest: str,
    ) -> None:
        """Bind saved identity and declared settings to exact selected local bytes.

        Args:
            report (dict[str, Any]): Shape-validated saved audit report.
            manifest (dict[str, Any]): File-verified expected bundle metadata.
            manifest_digest (str): Exact expected manifest-file digest.
        """
        if manifest["runtime"]["validated_device"] != "cpu":
            raise ValueError(_ERROR)
        expected = {
            "schema_version": "1.1.0", "status": "passed",
            "expected_manifest_sha256": manifest_digest,
            "bundle_id": manifest["bundle_id"],
            "checkpoint_sha256": manifest["files"]["checkpoint"]["sha256"],
            "expected_runtime": manifest["runtime"],
            "identity_scope": "advertised_bundle_and_checkpoint_only",
            "service_config_sha256": sha256_bytes(self._service_bytes),
            "service_configuration_scope": "declared_local_configuration_only",
            "scope": "observed_expiry_under_declared_timeout", "failure_code": None,
            "failed_case": None,
        }
        if any(report[key] != value for key, value in expected.items()):
            raise ValueError(_ERROR)


    @staticmethod
    def _validate_counts(report: dict[str, Any]) -> None:
        """Require exact bounded success counts and no unplanned operations.

        Args:
            report (dict[str, Any]): Shape-validated saved audit report.
        """
        expected = {
            "request_count": 7, "maximum_requests": 7, "completed_cases": 6,
            "automatic_retries": 0, "automatic_cleanup_requests": 0,
            "sensor_events_submitted": 0, "prediction_epochs_requested": 0,
        }
        if any(type(report[key]) is not int or report[key] != value
               for key, value in expected.items()):
            raise ValueError(_ERROR)


    @staticmethod
    def _validate_cases(cases: Any) -> None:
        """Require all six fixed cases in order with strict status and success types.

        Args:
            cases (Any): Case list from the shape-validated saved report.
        """
        if type(cases) is not list or len(cases) != len(_EXPECTED_CASES):
            raise ValueError(_ERROR)
        for case, (name, status) in zip(cases, _EXPECTED_CASES, strict=True):
            if type(case) is not dict or set(case) != {
                "name", "expected_status", "actual_status", "passed",
            }:
                raise ValueError(_ERROR)
            if (case["name"] != name or case["passed"] is not True
                    or type(case["expected_status"]) is not int or case["expected_status"] != status
                    or type(case["actual_status"]) is not int or case["actual_status"] != status):
                raise ValueError(_ERROR)


    def _validate_timing(self, report: dict[str, Any]) -> None:
        """Check exact timing fields, complete response bounds, and the declared local timeout.

        Args:
            report (dict[str, Any]): Shape-validated saved audit report.
        """
        timing = report["timing"]
        if type(timing) is not dict or set(timing) != _TIMING_FIELDS:
            raise ValueError(_ERROR)
        IdleResponseWindowEvidence.verify(report)
        if timing["declared_idle_timeout_seconds"] != self.service_settings.idle_timeout_seconds:
            raise ValueError(_ERROR)


    @staticmethod
    def _validate_integrity(integrity: Any) -> None:
        """Check the recovery integrity claim without attesting remote model state.

        Args:
            integrity (Any): Saved recovery-session integrity object.
        """
        if type(integrity) is not dict or set(integrity) != {
            "state_sha256", "evaluation_mode", "gradients_created", "weights_unchanged",
        }:
            raise ValueError(_ERROR)
        digest = integrity["state_sha256"]
        if (type(digest) is not str or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                or integrity["evaluation_mode"] is not True
                or integrity["gradients_created"] is not False
                or integrity["weights_unchanged"] is not True):
            raise ValueError(_ERROR)
