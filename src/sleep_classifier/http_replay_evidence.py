import argparse
import hashlib
import json
import logging
import math
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Any

from sleep_classifier.bundle_loader import inspect_bundle
from sleep_classifier.bundle_validation import sha256_bytes, strict_json_loads
from sleep_classifier.http_replay import HTTPReplayConfig
from sleep_classifier.http_replay_validation import load_replay_events
from sleep_classifier.session_protocol import validate_output

LOGGER = logging.getLogger(__name__)
_REPORT_FIELDS = frozenset({
    "schema_version", "status", "expected_manifest_sha256", "bundle_id", "checkpoint_sha256",
    "expected_runtime", "declared_device", "identity_scope", "input_events_sha256", "input_events",
    "accepted_events", "response_records", "responses_file", "responses_sha256",
    "request_timeout_seconds", "predicted_epochs", "skipped_epochs", "server_reported_integrity",
    "error", "automatic_retries", "failed_event_sequence", "observed_bundle_match",
    "observed_checkpoint_match",
})
_SAVED_JSON_EXPANSION_LIMIT = 8
_COUNT_FIELDS = (
    "input_events", "accepted_events", "response_records", "predicted_epochs", "skipped_epochs",
    "automatic_retries",
)


def _reject_symlinks(path: Path) -> None:
    """Reject linked path components without resolving them away first.

    Args:
        path (Path): Local file or evidence directory selected by the operator.
    """
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Linked evidence paths are not supported")


def _read_report(path: Path) -> dict[str, Any]:
    """Decode one regular report file within a fixed sixty-four-kibibyte bound.

    Args:
        path (Path): Saved acceptance report.
    """
    _reject_symlinks(path)
    if not path.is_file():
        raise ValueError("The saved report is missing")
    with path.open("rb") as source:
        data = source.read(65537)
    if len(data) > 65536:
        raise ValueError("The saved report exceeds its byte limit")
    report = strict_json_loads(data.decode("utf-8"))
    if type(report) is not dict or set(report) != _REPORT_FIELDS:
        raise ValueError("The saved report shape is unsupported")
    return report


class _SavedResponseReader:
    """Stream bounded saved records while hashing the original response bytes."""

    def __init__(self, path: Path, settings: HTTPReplayConfig) -> None:
        """Retain source and byte limits without reading the file.

        Args:
            path (Path): Fixed responses.jsonl file inside the evidence directory.
            settings (HTTPReplayConfig): Validated event and response bounds.
        """
        self.path = path
        # Saved JSON expands compact UTF-8 replies through spacing and ASCII escapes
        self.line_limit = settings.max_response_bytes * _SAVED_JSON_EXPANSION_LIMIT
        self.total_limit = settings.max_events * self.line_limit
        self.digest = hashlib.sha256()
        self.count = 0


    def records(self) -> Iterator[dict[str, Any]]:
        """Yield strict JSON records while retaining only one bounded line at a time."""
        _reject_symlinks(self.path)
        if not self.path.is_file():
            raise ValueError("Saved response records are missing")
        total = 0
        with self.path.open("rb") as source:
            while line := source.readline(self.line_limit + 1):
                total += len(line)
                if len(line) > self.line_limit or total > self.total_limit:
                    raise ValueError("Saved responses exceed the configured byte limits")
                record = strict_json_loads(line.decode("utf-8"))
                self.digest.update(line)
                self.count += 1
                yield record


class _SavedSessionValidator:
    """Check aggregate session evidence without reconstructing HTTP ownership or replies."""

    def __init__(self, manifest: dict[str, Any], events: list[dict[str, Any]]) -> None:
        """Bind expected identities and feasible source watermark values.

        Args:
            manifest (dict[str, Any]): File-verified expected bundle metadata.
            events (list[dict[str, Any]]): Complete bounded input session.
        """
        self.manifest = manifest
        self.events = events
        self.expected_identity = {
            "bundle_id": manifest["bundle_id"], "artifact_role": manifest["artifact_role"],
            "participant_id": events[0]["participant_id"], "session_id": events[0]["session_id"],
        }
        self.progress = self._source_progress(events)
        self.started = False
        self.summary: dict[str, Any] | None = None
        self.counts = {"prediction": 0, "skipped_epoch": 0}
        self.last_watermark = 0.0


    @staticmethod
    def _source_progress(events: list[dict[str, Any]]) -> set[float]:
        """Collect possible common watermarks and the explicit session end.

        Args:
            events (list[dict[str, Any]]): Ordered, schema-valid input session.
        """
        watermarks = {"heart_rate": 0.0, "motion": 0.0}
        progress = {0.0}
        latest_observation = 0.0
        for event in events:
            if event["type"] == "watermark":
                sensor, value = event["sensor"], event["time"]
                if value < watermarks[sensor]:
                    raise ValueError("Input watermarks move backward")
                watermarks[sensor] = value
                progress.add(min(watermarks.values()))
            elif event["type"] in {"heart_rate", "motion"}:
                latest_observation = max(latest_observation, event["time"])
        end = events[-1]["session_end_seconds"]
        if end < max(*watermarks.values(), latest_observation):
            raise ValueError("Input session end precedes source progress")
        progress.add(end)
        return progress


    @staticmethod
    def _strict_record_types(record: dict[str, Any]) -> None:
        """Reject fractional counters and integer substitutes for integrity booleans.

        Args:
            record (dict[str, Any]): Schema-valid saved output record.
        """
        integers = {
            "segment_id", "prediction", "history_epochs", "emitted_epochs", "predicted_epochs",
            "skipped_epochs", "duplicate_events", "discarded_tail_events", "peak_buffered_events",
            "max_buffered_events", "heart_sample_count", "motion_sample_count",
        }
        for mapping in (record, record.get("coverage", {})):
            if any(type(value) is not int for key, value in mapping.items() if key in integers):
                raise ValueError("Saved response counters require integer JSON values")
        if record["type"] == "session_finished":
            integrity = record["integrity"]
            if (integrity["weights_unchanged"] is not True
                    or integrity["evaluation_mode"] is not True
                    or integrity["gradients_created"] is not False):
                raise ValueError("Saved model integrity flags are invalid")


    def accept(self, record: dict[str, Any]) -> None:
        """Validate one record's schema, identity, lifecycle, and aggregate chronology.

        Args:
            record (dict[str, Any]): Next strict JSON response record.
        """
        validate_output(record)
        self._strict_record_types(record)
        if self.summary is not None:
            raise ValueError("Saved records follow session completion")
        if any(record[key] != value for key, value in self.expected_identity.items()):
            raise ValueError("Saved response identity differs from the selected inputs")
        kind = record["type"]
        if kind == "session_started":
            self._accept_start(record)
        elif not self.started:
            raise ValueError("Saved responses omit the initial start")
        elif kind == "session_finished":
            self.summary = record
        else:
            self._accept_epoch(record)


    def _accept_start(self, record: dict[str, Any]) -> None:
        """Match one initial start to the expected checkpoint and class ordering.

        Args:
            record (dict[str, Any]): Schema-valid session start record.
        """
        if (self.started or record["class_names"] != self.manifest["model"]["class_names"]
                or record["checkpoint_sha256"] != self.manifest["files"]["checkpoint"]["sha256"]):
            raise ValueError("Saved session start differs from the expected bundle")
        self.started = True


    def _accept_epoch(self, record: dict[str, Any]) -> None:
        """Check contiguous epochs and source-feasible, nondecreasing emission watermarks.

        Args:
            record (dict[str, Any]): Schema-valid prediction or coverage skip.
        """
        watermark = record["watermark_at_emission"]
        if (abs(record["time"] - 30 * sum(self.counts.values())) > 1e-8
                or watermark < self.last_watermark
                or watermark not in self.progress):
            raise ValueError("Saved epoch chronology is incompatible with the selected inputs")
        self.counts[record["type"]] += 1
        self.last_watermark = watermark


    def finish(self, report: dict[str, Any], count: int) -> None:
        """Match aggregate records and terminal counters to the complete source duration.

        Args:
            report (dict[str, Any]): Shape-validated saved acceptance report.
            count (int): Actual number of saved response records.
        """
        if not self.started or self.summary is None:
            raise ValueError("Saved response lifecycle is incomplete")
        summary = self.summary
        expected_epochs = math.floor(self.events[-1]["session_end_seconds"] / 30)
        if (count != report["response_records"] or count != 2 + sum(self.counts.values())
                or summary["emitted_epochs"] != expected_epochs
                or report["server_reported_integrity"] != summary["integrity"]):
            raise ValueError("Saved response totals differ from the selected report")
        pairs = (("prediction", "predicted_epochs"), ("skipped_epoch", "skipped_epochs"))
        for kind, field in pairs:
            if not self.counts[kind] == report[field] == summary[field]:
                raise ValueError("Saved epoch counters differ from the selected report")


class HTTPReplayEvidence:
    """Verify saved acceptance evidence without contacting or restoring its service."""

    def __init__(self, config_path: Path) -> None:
        """Resolve existing client settings without constructing an HTTP client.

        Args:
            config_path (Path): Replay YAML selecting expected bundle, inputs, and saved output.
        """
        self.config_path = config_path.resolve()
        try:
            self.settings = HTTPReplayConfig.load(self.config_path)
        except (ValueError, OSError):
            raise ValueError("HTTP replay evidence configuration is invalid") from None


    def verify(self) -> dict[str, Any]:
        """Return the original verified report with aggregate-only evidence scope."""
        try:
            return self._verify()
        except (ValueError, OSError, TypeError, KeyError, OverflowError, RecursionError):
            raise ValueError("Saved HTTP acceptance evidence is invalid or incompatible") from None


    def _verify(self) -> dict[str, Any]:
        """Verify bounded files, frozen local identity, schemas, chronology, and counters."""
        settings = self.settings
        for path in (settings.output_dir, settings.bundle_dir, settings.events_path):
            _reject_symlinks(path)
        if not settings.output_dir.is_dir():
            raise ValueError("The saved evidence directory is missing")
        entries = {path.name for path in islice(settings.output_dir.iterdir(), 3)}
        if entries != {"report.json", "responses.jsonl"}:
            raise ValueError("The saved evidence directory has unsupported contents")
        report = _read_report(settings.output_dir / "report.json")
        manifest = inspect_bundle(settings.bundle_dir)
        manifest_digest = sha256_bytes((settings.bundle_dir / "manifest.json").read_bytes())
        events = load_replay_events(settings.events_path, settings.max_events,
                                    settings.max_line_bytes)
        self._validate_report(report, manifest, manifest_digest, events)

        validator = _SavedSessionValidator(manifest, events)
        reader = _SavedResponseReader(settings.output_dir / "responses.jsonl", settings)
        for record in reader.records():
            validator.accept(record)
        if reader.digest.hexdigest() != report["responses_sha256"]:
            raise ValueError("Saved response bytes differ from their report")
        validator.finish(report, reader.count)
        return report


    @staticmethod
    def _validate_report(
        report: dict[str, Any], manifest: dict[str, Any], manifest_digest: str,
        events: list[dict[str, Any]],
    ) -> None:
        """Bind a strictly typed successful report to the selected bundle and source events.

        Args:
            report (dict[str, Any]): Exact version-one report fields.
            manifest (dict[str, Any]): File-verified expected bundle metadata.
            manifest_digest (str): Exact expected manifest-file digest.
            events (list[dict[str, Any]]): Bounded, complete source session.
        """
        canonical = json.dumps(events, sort_keys=True, separators=(",", ":"), allow_nan=False)
        expected = {
            "schema_version": "1.0.0", "status": "passed",
            "expected_manifest_sha256": manifest_digest,
            "bundle_id": manifest["bundle_id"],
            "checkpoint_sha256": manifest["files"]["checkpoint"]["sha256"],
            "expected_runtime": manifest["runtime"],
            "declared_device": manifest["runtime"]["validated_device"],
            "identity_scope": "advertised_bundle_and_checkpoint_only",
            "input_events_sha256": sha256_bytes(canonical.encode()),
            "responses_file": "responses.jsonl", "error": None, "failed_event_sequence": None,
        }
        if any(report[key] != value for key, value in expected.items()):
            raise ValueError("The saved report does not match the selected evidence")
        if any(type(report[key]) is not int or report[key] < 0 for key in _COUNT_FIELDS):
            raise ValueError("The saved report counters must be nonnegative integers")
        if (report["accepted_events"] != len(events) or report["input_events"] != len(events)
                or report["automatic_retries"] != 0 or report["observed_bundle_match"] is not True
                or report["observed_checkpoint_match"] is not True):
            raise ValueError("The saved report does not describe complete accepted inputs")
        integrity = report["server_reported_integrity"]
        if (type(integrity) is not dict
                or set(integrity) != {"state_sha256", "weights_unchanged", "evaluation_mode",
                                     "gradients_created"}
                or integrity["weights_unchanged"] is not True
                or integrity["evaluation_mode"] is not True
                or integrity["gradients_created"] is not False):
            raise ValueError("The saved report integrity flags are invalid")
        timeout = report["request_timeout_seconds"]
        if type(timeout) not in (int, float) or not 0 < timeout <= 60 or not math.isfinite(timeout):
            raise ValueError("The saved report timeout is invalid")


class HTTPReplayRunPlan:
    """Select a new network run or explicit reuse of complete verified local evidence."""

    def __init__(self, config_path: Path, reuse_verified: bool = True) -> None:
        """Retain explicit reuse intent without creating or replacing saved output.

        Args:
            config_path (Path): Replay YAML with the selected output directory.
            reuse_verified (bool): Whether compatible completed evidence permits offline reuse.
        """
        if type(reuse_verified) is not bool:
            raise ValueError("reuse_verified must be a boolean")
        self.evidence = HTTPReplayEvidence(config_path)
        self.reuse_verified = reuse_verified


    def prepare(self) -> dict[str, Any]:
        """Return run or reuse intent while rejecting existing failed or incompatible evidence."""
        output = self.evidence.settings.output_dir
        if not output.exists() and not output.is_symlink():
            return {"action": "run", "report": None}
        report = self.evidence.verify()
        if not self.reuse_verified:
            raise FileExistsError("Verified HTTP evidence exists; choose a fresh output directory")
        return {"action": "reuse", "report": report}


def main(argv: list[str] | None = None) -> None:
    """Inspect saved HTTP acceptance evidence without any network operation or output write.

    Args:
        argv (list[str] | None): Optional CLI arguments, defaulting to process arguments.
    """
    parser = argparse.ArgumentParser(description="Verify saved HTTP acceptance evidence offline")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        report = HTTPReplayEvidence(args.config).verify()
    except ValueError:
        LOGGER.error("Saved HTTP acceptance evidence is invalid or incompatible")
        raise SystemExit(1) from None
    LOGGER.info("Offline HTTP evidence passed: events=%d records=%d; aggregate scope only",
                report["accepted_events"], report["response_records"])


if __name__ == "__main__":
    main()
