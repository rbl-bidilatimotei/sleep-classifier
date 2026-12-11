import argparse
import logging
import re
from itertools import islice
from pathlib import Path
from typing import Any

from sleep_classifier.bundle_loader import inspect_bundle
from sleep_classifier.bundle_validation import sha256_bytes, strict_json_loads
from sleep_classifier.http_lifecycle_audit import HTTPServiceAuditConfig

LOGGER = logging.getLogger(__name__)
_REPORT_FIELDS = frozenset({
    "schema_version", "status", "expected_manifest_sha256", "bundle_id", "checkpoint_sha256",
    "expected_runtime", "identity_scope", "cases", "request_count", "maximum_requests",
    "completed_cases", "failure_code", "failed_case", "server_reported_integrity",
    "automatic_retries", "planned_owner_cancellation_passed", "automatic_cleanup_requests",
    "sensor_events_submitted", "prediction_epochs_requested",
})
_EXPECTED_CASES = (
    ("start", 200), ("competing_start_rejected", 409), ("wrong_owner_finish_rejected", 403),
    ("future_sequence_rejected", 409), ("stale_sequence_rejected", 409),
    ("wrong_owner_cancel_rejected", 403), ("future_cancel_sequence_rejected", 409),
    ("owner_cancel", 200), ("former_owner_rejected", 409), ("recovery_start", 200),
    ("recovery_finish", 200),
)


def _reject_symlinks(path: Path) -> None:
    """Reject linked path components before opening saved evidence.

    Args:
        path (Path): Selected local evidence or expected bundle path.
    """
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Linked lifecycle evidence paths are not supported")


class HTTPLifecycleEvidence:
    """Check saved lifecycle claims without reconstructing requests or contacting a service."""

    def __init__(self, config_path: Path) -> None:
        """Resolve existing audit settings without executing its network workflow.

        Args:
            config_path (Path): Audit YAML selecting expected bundle and saved evidence.
        """
        self.config_path = config_path.resolve()
        try:
            self.settings = HTTPServiceAuditConfig.load(self.config_path)
        except (ValueError, OSError):
            raise ValueError("Lifecycle evidence configuration is invalid") from None


    def verify(self) -> dict[str, Any]:
        """Return the original successful report after checking bounded local evidence."""
        try:
            report = self._read_report()
            self._validate_identity(report)
            self._validate_counts(report)
            self._validate_cases(report["cases"])
            self._validate_integrity(report["server_reported_integrity"])
            return report
        except (ValueError, OSError, TypeError, KeyError, OverflowError, RecursionError):
            raise ValueError("Saved lifecycle evidence is invalid or incompatible") from None


    def _read_report(self) -> dict[str, Any]:
        """Read one strict report within sixty-four kibibytes and reject unrelated files."""
        directory = self.settings.output_dir
        for path in (directory, self.settings.bundle_dir):
            _reject_symlinks(path)
        if not directory.is_dir():
            raise ValueError("Saved lifecycle evidence is missing")
        if {path.name for path in islice(directory.iterdir(), 2)} != {"report.json"}:
            raise ValueError("Saved lifecycle evidence has unsupported contents")
        path = directory / "report.json"
        _reject_symlinks(path)
        if not path.is_file():
            raise ValueError("Saved lifecycle report is missing")
        with path.open("rb") as source:
            data = source.read(65537)
        if len(data) > 65536:
            raise ValueError("Saved lifecycle report exceeds its byte limit")
        report = strict_json_loads(data.decode("utf-8"))
        if type(report) is not dict or set(report) != _REPORT_FIELDS:
            raise ValueError("Saved lifecycle report shape is unsupported")
        return report


    def _validate_identity(self, report: dict[str, Any]) -> None:
        """Bind saved claims to exact expected bundle bytes without a runtime execution check.

        Args:
            report (dict[str, Any]): Shape-validated saved audit report.
        """
        manifest = inspect_bundle(self.settings.bundle_dir)
        digest = sha256_bytes((self.settings.bundle_dir / "manifest.json").read_bytes())
        expected = {
            "schema_version": "1.0.0", "status": "passed", "expected_manifest_sha256": digest,
            "bundle_id": manifest["bundle_id"],
            "checkpoint_sha256": manifest["files"]["checkpoint"]["sha256"],
            "expected_runtime": manifest["runtime"],
            "identity_scope": "advertised_bundle_and_checkpoint_only",
            "failure_code": None, "failed_case": None,
        }
        if any(report[key] != value for key, value in expected.items()):
            raise ValueError("Saved lifecycle report differs from the selected bundle or scope")


    @staticmethod
    def _validate_counts(report: dict[str, Any]) -> None:
        """Require exact successful bounded-request counts and no unplanned operations.

        Args:
            report (dict[str, Any]): Shape-validated saved audit report.
        """
        counts = {
            "request_count": 12, "maximum_requests": 12, "completed_cases": 11,
            "automatic_retries": 0, "automatic_cleanup_requests": 0,
            "sensor_events_submitted": 0, "prediction_epochs_requested": 0,
        }
        if any(type(report[key]) is not int or report[key] != value
               for key, value in counts.items()):
            raise ValueError("Saved lifecycle counters differ from the bounded audit")
        if report["planned_owner_cancellation_passed"] is not True:
            raise ValueError("Saved lifecycle evidence does not confirm planned owner cancellation")


    @staticmethod
    def _validate_cases(cases: Any) -> None:
        """Require all fixed cases in order with strict success flags and status values.

        Args:
            cases (Any): Saved case list from the shape-validated report.
        """
        if type(cases) is not list or len(cases) != len(_EXPECTED_CASES):
            raise ValueError("Saved lifecycle cases are incomplete")
        for case, (name, status) in zip(cases, _EXPECTED_CASES, strict=True):
            if type(case) is not dict or set(case) != {
                "name", "expected_status", "actual_status", "passed",
            }:
                raise ValueError("Saved lifecycle case shape is unsupported")
            if (case["name"] != name or case["passed"] is not True
                    or type(case["expected_status"]) is not int or case["expected_status"] != status
                    or type(case["actual_status"]) is not int or case["actual_status"] != status):
                raise ValueError("Saved lifecycle case differs from the fixed successful audit")


    @staticmethod
    def _validate_integrity(integrity: Any) -> None:
        """Check the recovery session's integrity claim without attesting remote model state.

        Args:
            integrity (Any): Saved terminal integrity claim.
        """
        if type(integrity) is not dict or set(integrity) != {
            "state_sha256", "evaluation_mode", "gradients_created", "weights_unchanged",
        }:
            raise ValueError("Saved lifecycle integrity shape is unsupported")
        digest = integrity["state_sha256"]
        if (type(digest) is not str or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                or integrity["evaluation_mode"] is not True
                or integrity["gradients_created"] is not False
                or integrity["weights_unchanged"] is not True):
            raise ValueError("Saved lifecycle integrity flags are invalid")


def main(argv: list[str] | None = None) -> None:
    """Verify saved lifecycle evidence without issuing HTTP requests or writing results.

    Args:
        argv (list[str] | None): Optional arguments, defaulting to process arguments.
    """
    parser = argparse.ArgumentParser(description="Verify saved lifecycle audit evidence offline")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        report = HTTPLifecycleEvidence(args.config).verify()
    except ValueError:
        LOGGER.error("Saved lifecycle evidence is invalid or incompatible")
        raise SystemExit(1) from None
    LOGGER.info("Offline lifecycle evidence passed: cases=%d requests=%d; saved claims only",
                report["completed_cases"], report["request_count"])


if __name__ == "__main__":
    main()
