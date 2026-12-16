import hashlib
import json
import re
from pathlib import Path
from typing import Any

from sleep_classifier.bundle_validation import strict_json_loads
from sleep_classifier.http_replay import HTTPReplayConfig
from sleep_classifier.http_replay_evidence import _SavedResponseReader
from sleep_classifier.http_replay_validation import load_replay_events

_REPORT_FIELDS = {
    "schema_version", "status", "scope", "fault_sequence", "control", "fault",
    "records_match", "records_sha256", "inputs_sha256", "predicted_epochs",
    "skipped_epochs", "server_reported_integrity", "package_preflight", "expected_runtime",
}
_REVIEW_FLAGS = (
    "package_preflight_matches", "deployment_manifest_matches", "synthetic_input_digest_matches",
    "historical_records_match_after_bundle_id_only", "historical_state_digest_matches",
)


def _canonical(value: Any) -> bytes:
    """Encode audit digest inputs and distinguish booleans from numeric fields.

    Args:
        value (Any): Strict JSON value or a validated saved record collection.
    """
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def _read(path: Path) -> tuple[dict[str, Any], str]:
    """Read one bounded, unlinked JSON object and hash its exact bytes.

    Args:
        path (Path): Archived recovery report or its companion review.
    """
    if any(part.is_symlink() for part in (path, *path.parents)) or not path.is_file():
        raise ValueError("Invalid archived recovery evidence path")
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("Archived recovery evidence exceeds its byte limit")
    record = strict_json_loads(raw.decode())
    if type(record) is not dict:
        raise ValueError("Archived recovery evidence requires a JSON object")
    return record, hashlib.sha256(raw).hexdigest()


def _check_audit(report: dict[str, Any], review: dict[str, Any], digest: str) -> None:
    """Check the reviewed notebook-60 result and exact control and fault counters.

    Args:
        report (dict[str, Any]): Archived recovery result.
        review (dict[str, Any]): Companion offline operator review.
        digest (str): SHA-256 of the selected report bytes.
    """
    if (set(report) != _REPORT_FIELDS or report["schema_version"] != "1.0.0"
            or report["status"] != "passed" or report["scope"] != "loopback_response_loss_recovery"
            or report["records_match"] is not True
            or _canonical([report["fault_sequence"], report["predicted_epochs"],
                           report["skipped_epochs"]]) != b"[35, 2, 1]"):
        raise ValueError("Recovery audit result is incomplete")
    for label, retries in (("control", 0), ("fault", 1)):
        expected = {
            "accepted_events": 76, "event_requests": 76 + retries, "retries": retries,
            "exact_receipt_recovered": bool(retries), "duplicate_records_released": 0,
        }
        if _canonical(report[label]) != _canonical(expected):
            raise ValueError("Recovery audit request or deduplication counts differ")
    if (review.get("status") != "passed"
            or review.get("mode") != "offline_operator_evidence_review"
            or review.get("report_sha256") != digest
            or _canonical(review.get("saved_notebook_errors")) != b"0"
            or any(review.get(flag) is not True for flag in _REVIEW_FLAGS)):
        raise ValueError("Recovery operator review does not bind the selected report")


def _check_identity(report: dict[str, Any], manifest: dict[str, Any]) -> None:
    """Link the recovery package to the previously verified frozen CPU checkpoint.

    Args:
        report (dict[str, Any]): Successful reviewed recovery result.
        manifest (dict[str, Any]): File-verified legacy replay bundle.
    """
    runtime = report["expected_runtime"]
    package = report["package_preflight"]
    wheel = package["wheel"]
    if (manifest["runtime"]["validated_device"] != "cpu"
            or set(runtime) != {"source_revision", "project_version", "python_requires",
                                "validated_device"}
            or runtime["validated_device"] != "cpu"
            or not re.fullmatch(r"[a-f0-9]{40}", runtime["source_revision"])
            or runtime["project_version"] != manifest["runtime"]["project_version"]
            or runtime["python_requires"] != manifest["runtime"]["python_requires"]):
        raise ValueError("Invalid recovery runtime metadata")
    if (package["status"] != "passed" or package["scope"] != "offline_package_preflight"
            or package["checkpoint_sha256"] != manifest["files"]["checkpoint"]["sha256"]
            or package["source_checkpoint_sha256"]
            != manifest["provenance"]["source_checkpoint_sha256"]
            or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", package["bundle_id"])
            or not re.fullmatch(r"[a-f0-9]{64}", package["wheel_sha256"])
            or wheel["status"] != "passed"
            or wheel["source_revision"] != runtime["source_revision"]
            or wheel["project_version"] != runtime["project_version"]
            or wheel["dataset_payloads"] is not False or wheel["model_payloads"] is not False):
        raise ValueError("Recovery package differs from the frozen source or recorded runtime")


def verify_recovery(
    path: Path, manifest: dict[str, Any], replay: dict[str, Any], settings: HTTPReplayConfig,
) -> dict[str, Any]:
    """Verify archived recovery with paired replay digests and return a narrow display summary.

    Args:
        path (Path): Archived operator report with a sibling verification.json.
        manifest (dict[str, Any]): Verified baseline service bundle metadata.
        replay (dict[str, Any]): Completed and verified HTTP replay evidence.
        settings (HTTPReplayConfig): Validated source event and response locations.
    """
    report, digest = _read(path)
    review, _ = _read(path.with_name("verification.json"))
    _check_audit(report, review, digest)
    _check_identity(report, manifest)
    if _canonical(report["server_reported_integrity"]) != _canonical(
        replay["server_reported_integrity"],
    ):
        raise ValueError("Recovery model state differs from the verified replay")

    events = load_replay_events(settings.events_path, 76, min(settings.max_line_bytes, 4096))
    if (len(events) != 76
            or _canonical(events[35]) != _canonical({
                "type": "watermark", "sensor": "motion", "time": 30, "schema_version": "1.0.0",
            })
            or hashlib.sha256(_canonical(events)).hexdigest() != report["inputs_sha256"]):
        raise ValueError("Recovery audit inputs differ from the selected replay")

    package = report["package_preflight"]
    reader = _SavedResponseReader(settings.output_dir / "responses.jsonl", settings)
    records = []
    for record in reader.records():
        if len(records) == 5:
            raise ValueError("Recovery replay requires five saved records")
        records.append(dict(record, bundle_id=package["bundle_id"]))
    if (len(records) != 5 or reader.digest.hexdigest() != replay["responses_sha256"]
            or hashlib.sha256(_canonical(records)).hexdigest() != report["records_sha256"]):
        raise ValueError("Recovery output digest differs from the verified replay")
    fields = ("control", "fault", "fault_sequence", "records_match", "records_sha256",
              "inputs_sha256", "predicted_epochs", "skipped_epochs", "server_reported_integrity")
    return {
        **{key: report[key] for key in fields},
        "bundle_id": package["bundle_id"],
        "checkpoint_sha256": package["checkpoint_sha256"],
        "wheel_sha256": package["wheel_sha256"],
        "runtime": report["expected_runtime"],
        "records_match_verified_replay_after_bundle_id": True,
    }
