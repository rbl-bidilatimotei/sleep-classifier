import argparse
import hashlib
import json
import logging
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml

from sleep_classifier.acceptance_handoff import pack_handoff, write_manifest
from sleep_classifier.acceptance_html import ServiceAcceptanceHTML
from sleep_classifier.bundle_loader import inspect_bundle
from sleep_classifier.bundle_publication import publish_directory
from sleep_classifier.http_idle_evidence import HTTPIdleEvidence
from sleep_classifier.http_lifecycle_evidence import HTTPLifecycleEvidence
from sleep_classifier.http_recovery_evidence import verify_recovery
from sleep_classifier.http_replay_evidence import HTTPReplayEvidence

LOGGER = logging.getLogger(__name__)
_LIMITATIONS = (
    "Saved aggregate evidence does not establish current service readiness.",
    "Local checks do not authenticate the evidence with a trusted signature.",
    "The reports do not independently attest remote code, device, model weights, or HTTP origin.",
    "Saved records omit ownership envelopes and exact request-to-record associations.",
    "Saved native backend evidence adds no Linux replay or accuracy result.",
)
_REPLAY_FIELDS = (
    "accepted_events", "predicted_epochs", "skipped_epochs", "response_records",
    "automatic_retries", "server_reported_integrity",
)
_LIFECYCLE_FIELDS = (
    "request_count", "maximum_requests", "completed_cases", "cases",
    "planned_owner_cancellation_passed", "automatic_cleanup_requests", "server_reported_integrity",
)

_IDLE_FIELDS = (
    "request_count", "maximum_requests", "completed_cases", "cases", "timing",
    "server_reported_integrity", "service_config_sha256", "service_configuration_scope",
    "automatic_retries", "automatic_cleanup_requests", "sensor_events_submitted",
    "prediction_epochs_requested",
)


def _reject_symlinks(path: Path) -> None:
    """Reject linked path components before reading or publishing local evidence.

    Args:
        path (Path): Selected local file or directory without prior symlink resolution.
    """
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Linked acceptance-report paths are not supported")


def _bounded_digest(path: Path, limit: int) -> str:
    """Hash a regular source file with a fixed memory and byte bound.

    Args:
        path (Path): Selected immutable source file.
        limit (int): Maximum supported source bytes.
    """
    _reject_symlinks(path)
    if not path.is_file():
        raise ValueError("Acceptance-report source file is missing")
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as source:
        while chunk := source.read(min(1048576, limit - count + 1)):
            count += len(chunk)
            if count > limit:
                raise ValueError("Acceptance-report source exceeds its byte limit")
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ServiceAcceptanceConfig:
    """Select existing evidence configurations and one fresh report destination."""

    replay_config: Path
    lifecycle_config: Path
    output_dir: Path
    idle_config: Path | None = None
    recovery_report: Path | None = None

    @classmethod
    def load(cls, path: Path) -> "ServiceAcceptanceConfig":
        """Read exact supported settings without removing symlink path components.

        Args:
            path (Path): Acceptance YAML with paths relative to its directory.
        """
        path = path.absolute()
        _reject_symlinks(path)
        with path.open("rb") as stream:
            encoded = stream.read(65537)
        if len(encoded) > 65536:
            raise ValueError("Acceptance configuration exceeds its byte limit")
        try:
            settings = yaml.safe_load(encoded.decode("utf-8"))
        except (yaml.YAMLError, UnicodeError):
            raise ValueError("Acceptance configuration is invalid") from None
        required = {"replay_config", "lifecycle_config", "output_dir"}
        if (type(settings) is not dict or not required <= settings.keys()
                or settings.keys() - required - {"idle_config", "recovery_report"}):
            raise ValueError("Acceptance configuration requires the documented paths only")
        for name, value in settings.items():
            if type(value) is not str or not value.strip():
                raise ValueError("Acceptance paths must be nonempty strings")
            settings[name] = path.parent / value
        return cls(**settings)


class ServiceAcceptanceReport:
    """Combine verified saved evidence without contacting or restoring its service."""

    def __init__(self, config_path: Path) -> None:
        """Bind existing evidence configurations without creating report output.

        Args:
            config_path (Path): Acceptance YAML selecting saved evidence and destination.
        """
        self.config_path = config_path.absolute()
        initial_config = _bounded_digest(self.config_path, 65536)
        self.settings = ServiceAcceptanceConfig.load(self.config_path)
        for path in (self.settings.replay_config, self.settings.lifecycle_config):
            _reject_symlinks(path)
        self._configuration_digests = {
            "acceptance_config": initial_config,
            "replay_config": _bounded_digest(self.settings.replay_config, 65536),
            "lifecycle_config": _bounded_digest(self.settings.lifecycle_config, 65536),
        }
        self.replay = HTTPReplayEvidence(self.settings.replay_config)
        self.lifecycle = HTTPLifecycleEvidence(self.settings.lifecycle_config)
        self.idle: HTTPIdleEvidence | None = None
        if self.settings.idle_config is not None:
            _reject_symlinks(self.settings.idle_config)
            self.idle = HTTPIdleEvidence(self.settings.idle_config)
            self._configuration_digests.update({
                "idle_config": _bounded_digest(self.settings.idle_config, 65536),
                "idle_service_config": _bounded_digest(self.idle.settings.service_config, 65536),
            })


    def build(self) -> dict[str, Any]:
        """Return a deterministic report after verifying and pinning the selected source bytes."""
        try:
            report, _ = self._build_snapshot()
            return report
        except (ValueError, OSError, TypeError, KeyError, OverflowError, RecursionError):
            raise ValueError("Saved service acceptance evidence is invalid") from None


    def run(self, *, handoff: bool = False, output_dir: Path | None = None) -> Path:
        """Publish fresh verified JSON and escaped HTML with an optional checksum manifest.

        Args:
            handoff (bool): Include a checksum manifest in the same atomic publication.
            output_dir (Path | None): Fresh destination override for this publication.
        """
        destination = self.settings.output_dir if output_dir is None else output_dir.absolute()
        self._validate_output(destination)
        report, snapshot = self._build_snapshot()
        rendered = ServiceAcceptanceHTML(report).render()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".service-acceptance-", dir=destination.parent) as tmp:
            staging = Path(tmp)
            (staging / "report.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
            )
            (staging / "index.html").write_text(rendered, encoding="utf-8")
            if handoff:
                write_manifest(staging)
            self._assert_sources_unchanged(snapshot)
            _reject_symlinks(destination)
            publish_directory(staging, destination)
        return destination / "report.json"


    def run_zip(self, destination: Path) -> tuple[Path, str]:
        """Publish a verified acceptance ZIP and return its manifest digest.

        Args:
            destination (Path): Fresh archive path outside the selected source evidence.
        """
        destination = destination.absolute()
        self._validate_output(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".acceptance-export-", dir=destination.parent) as tmp:
            report = self.run(handoff=True, output_dir=Path(tmp) / "handoff")
            digest = pack_handoff(report.parent, destination)
        return destination, digest


    def _build_snapshot(self) -> tuple[dict[str, Any], dict[str, str]]:
        """Verify report bindings between two bounded snapshots of the same source files."""
        before = self._source_snapshot()
        replay = self.replay.verify()
        lifecycle = self.lifecycle.verify()
        self._match_reports(replay, lifecycle)
        idle = self.idle.verify() if self.idle is not None else None
        if idle is not None:
            self._match_reports(replay, idle)
        manifest = inspect_bundle(self.replay.settings.bundle_dir)
        self._match_manifest(manifest, replay, before["replay_manifest"])
        report = self._compose(manifest, replay, lifecycle, before)
        if idle is not None:
            self._include_idle_evidence(report, idle, before)
        if self.settings.recovery_report is not None:
            report["response_loss_recovery"] = verify_recovery(
                self.settings.recovery_report, manifest, replay, self.replay.settings,
            )
            report["schema_version"] = "1.2.0"
            for name in ("recovery_report", "recovery_review"):
                report["provenance"][f"{name}_sha256"] = before[name]
            report["limitations"].append(
                "Recovery covers one controlled prediction-reply loss. Package identity comes "
                "from the archived operator review and the recovery runtime is listed separately."
            )
        self._assert_sources_unchanged(before)
        return report, before


    def _source_snapshot(self) -> dict[str, str]:
        """Hash bounded settings, inputs, manifests, and saved reports without loading a model."""
        replay, lifecycle = self.replay.settings, self.lifecycle.settings
        response_bound = 8 * replay.max_events * replay.max_response_bytes
        sources = {
            "acceptance_config": (self.config_path, 65536),
            "replay_config": (self.settings.replay_config, 65536),
            "lifecycle_config": (self.settings.lifecycle_config, 65536),
            "replay_manifest": (replay.bundle_dir / "manifest.json", 1048576),
            "lifecycle_manifest": (lifecycle.bundle_dir / "manifest.json", 1048576),
            "replay_events": (replay.events_path, replay.max_events * replay.max_line_bytes),
            "replay_report": (replay.output_dir / "report.json", 65536),
            "replay_responses": (replay.output_dir / "responses.jsonl", response_bound),
            "lifecycle_report": (lifecycle.output_dir / "report.json", 65536),
        }
        if self.idle is not None:
            assert self.settings.idle_config is not None
            sources.update({
                "idle_config": (self.settings.idle_config, 65536),
                "idle_manifest": (self.idle.settings.bundle_dir / "manifest.json", 1048576),
                "idle_service_config": (self.idle.settings.service_config, 65536),
                "idle_report": (self.idle.settings.output_dir / "report.json", 65536),
            })
        if self.settings.recovery_report is not None:
            path = self.settings.recovery_report
            sources.update(recovery_report=(path, 65536),
                           recovery_review=(path.with_name("verification.json"), 65536))
        snapshot = {name: _bounded_digest(path, limit) for name, (path, limit) in sources.items()}
        if any(snapshot[key] != value for key, value in self._configuration_digests.items()):
            raise ValueError("Acceptance configuration changed after selection")
        return snapshot


    def _assert_sources_unchanged(self, snapshot: dict[str, str]) -> None:
        """Reject source changes before returning a report or publishing its files.

        Args:
            snapshot (dict[str, str]): Original bounded source-file digests.
        """
        if self._source_snapshot() != snapshot:
            raise ValueError("Acceptance evidence changed during verification")
        # Recheck packaged file hashes without deserializing checkpoint bytes
        left = inspect_bundle(self.replay.settings.bundle_dir)
        right = inspect_bundle(self.lifecycle.settings.bundle_dir)
        if left != right:
            raise ValueError("Acceptance bundles changed during verification")
        if self.idle is not None and inspect_bundle(self.idle.settings.bundle_dir) != left:
            raise ValueError("Acceptance idle bundle changed during verification")


    @staticmethod
    def _match_reports(reference: dict[str, Any], candidate: dict[str, Any]) -> None:
        """Match expected bundle identity and fixed-state claims across the saved reports.

        Args:
            reference (dict[str, Any]): Verified completed HTTP replay report.
            candidate (dict[str, Any]): Another verified report selected for the same bundle.
        """
        fields = ("expected_manifest_sha256", "bundle_id", "checkpoint_sha256",
                  "expected_runtime", "server_reported_integrity")
        if any(reference[field] != candidate[field] for field in fields):
            raise ValueError("Saved report identity or fixed-state claims differ")


    @staticmethod
    def _match_manifest(
        manifest: dict[str, Any], replay: dict[str, Any], manifest_digest: str,
    ) -> None:
        """Bind the consolidated view to the currently verified expected manifest.

        Args:
            manifest (dict[str, Any]): File-verified expected bundle metadata.
            replay (dict[str, Any]): Completed replay report already matched to the audit.
            manifest_digest (str): Exact expected manifest-file digest.
        """
        expected = {
            "expected_manifest_sha256": manifest_digest, "bundle_id": manifest["bundle_id"],
            "checkpoint_sha256": manifest["files"]["checkpoint"]["sha256"],
            "expected_runtime": manifest["runtime"],
        }
        if any(replay[field] != value for field, value in expected.items()):
            raise ValueError("Saved reports differ from the selected expected manifest")


    @staticmethod
    def _compose(
        manifest: dict[str, Any], replay: dict[str, Any], lifecycle: dict[str, Any],
        snapshot: dict[str, str],
    ) -> dict[str, Any]:
        """Assemble only validated metadata, aggregate checks, and source digests.

        Args:
            manifest (dict[str, Any]): File-verified expected bundle metadata.
            replay (dict[str, Any]): Verified completed replay evidence.
            lifecycle (dict[str, Any]): Verified lifecycle evidence.
            snapshot (dict[str, str]): Original bounded source digests.
        """
        return {
            "schema_version": "1.0.0", "status": "passed",
            "scope": "saved_evaluation_evidence_only",
            "bundle": {
                "bundle_id": manifest["bundle_id"], "artifact_role": manifest["artifact_role"],
                "checkpoint_sha256": manifest["files"]["checkpoint"]["sha256"],
                "manifest_sha256": snapshot["replay_manifest"],
                "declared_device": manifest["runtime"]["validated_device"],
                "runtime": deepcopy(manifest["runtime"]),
                "backend_validation": deepcopy(manifest.get("backend_validation")),
            },
            "replay": {key: deepcopy(replay[key]) for key in _REPLAY_FIELDS},
            "lifecycle": {key: deepcopy(lifecycle[key]) for key in _LIFECYCLE_FIELDS},
            "provenance": {
                "expected_manifest_sha256": snapshot["replay_manifest"],
                "replay_report_sha256": snapshot["replay_report"],
                "replay_responses_sha256": snapshot["replay_responses"],
                "lifecycle_report_sha256": snapshot["lifecycle_report"],
            },
            "limitations": list(_LIMITATIONS),
        }


    @staticmethod
    def _include_idle_evidence(
        report: dict[str, Any], idle: dict[str, Any], snapshot: dict[str, str],
    ) -> None:
        """Extend a fresh summary only when strict idle evidence was selected and verified.

        Args:
            report (dict[str, Any]): Newly composed legacy-compatible summary.
            idle (dict[str, Any]): Verified version-1.1 idle audit claims.
            snapshot (dict[str, str]): Pinned source-file identities.
        """
        report["schema_version"] = "1.1.0"
        report["idle_expiry"] = {key: deepcopy(idle[key]) for key in _IDLE_FIELDS}
        report["provenance"].update({
            "idle_report_sha256": snapshot["idle_report"],
            "idle_service_config_sha256": snapshot["idle_service_config"],
        })
        report["limitations"].append(
            "Idle timing assumes the declared local configuration; remote timeout and exact lazy "
            "cleanup are not independently attested."
        )


    def _validate_output(self, destination: Path) -> None:
        """Keep publication fresh and separate from every selected source location.

        Args:
            destination (Path): Selected publication directory before symlink resolution.
        """
        _reject_symlinks(destination)
        if destination.exists():
            raise FileExistsError("Acceptance report output exists; choose a fresh directory")
        resolved = destination.resolve()
        replay, lifecycle = self.replay.settings, self.lifecycle.settings
        directories = (replay.bundle_dir, lifecycle.bundle_dir,
                       replay.output_dir, lifecycle.output_dir)
        files = (self.config_path, self.settings.replay_config, self.settings.lifecycle_config,
                 replay.events_path)
        if self.idle is not None:
            assert self.settings.idle_config is not None
            directories += (self.idle.settings.bundle_dir, self.idle.settings.output_dir)
            files += (self.settings.idle_config, self.idle.settings.service_config)
        if self.settings.recovery_report is not None:
            path = self.settings.recovery_report
            files += (path, path.with_name("verification.json"))
        for source in (*directories, *files):
            protected = source.resolve()
            if resolved.is_relative_to(protected) or protected.is_relative_to(resolved):
                raise ValueError("Acceptance output overlaps selected source evidence")


def main(argv: list[str] | None = None) -> None:
    """Publish one explicitly requested static report from existing local evidence.

    Args:
        argv (list[str] | None): Optional arguments, defaulting to process arguments.
    """
    parser = argparse.ArgumentParser(description="Build an offline service acceptance report")
    parser.add_argument("--config", type=Path, required=True)
    format_flags = parser.add_mutually_exclusive_group()
    format_flags.add_argument("--handoff", action="store_true")
    format_flags.add_argument("--handoff-zip", type=Path, metavar="DESTINATION")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", action="store_true", required=True)
    args = parser.parse_args(argv)
    if args.handoff_zip is not None and args.output is not None:
        parser.error("--handoff-zip selects its own destination")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        experiment = ServiceAcceptanceReport(args.config)
        if args.handoff_zip is not None:
            archive, digest = experiment.run_zip(args.handoff_zip)
            LOGGER.info("Offline acceptance ZIP saved to %s", archive)
            LOGGER.info("Manifest SHA-256 %s", digest)
            return
        report = experiment.run(handoff=args.handoff, output_dir=args.output)
    except (ValueError, OSError):
        LOGGER.error("Service acceptance report failed; preserve the selected evidence")
        raise SystemExit(1) from None
    LOGGER.info("Offline service acceptance report saved: %s", report)


if __name__ == "__main__":
    main()
