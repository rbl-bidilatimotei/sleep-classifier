import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx2 as httpx
import pytest
import torch
import yaml

from sleep_classifier import http_lifecycle_evidence
from sleep_classifier.bundle_runtime import RuntimeIdentity
from sleep_classifier.http_lifecycle_audit import HTTPServiceAuditConfig
from sleep_classifier.http_lifecycle_evidence import HTTPLifecycleEvidence, main

CASES = (
    ("start", 200), ("competing_start_rejected", 409), ("wrong_owner_finish_rejected", 403),
    ("future_sequence_rejected", 409), ("stale_sequence_rejected", 409),
    ("wrong_owner_cancel_rejected", 403), ("future_cancel_sequence_rejected", 409),
    ("owner_cancel", 200), ("former_owner_rejected", 409), ("recovery_start", 200),
    ("recovery_finish", 200),
)


@pytest.fixture(autouse=True)
def forbid_execution(monkeypatch: pytest.MonkeyPatch) -> dict[str, Mock]:
    """Forbid network construction, checkpoint restoration, and runtime validation.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped guard replacements.
    """
    guards = {name: Mock(side_effect=AssertionError("Offline verification executed a service"))
              for name in ("http", "weights", "runtime")}
    monkeypatch.setattr(httpx, "Client", guards["http"])
    monkeypatch.setattr(torch, "load", guards["weights"])
    monkeypatch.setattr(RuntimeIdentity, "verify", guards["runtime"])
    return guards


@pytest.fixture
def lifecycle_evidence_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create complete saved synthetic audit claims with metadata-only bundle inspection.

    Args:
        tmp_path (Path): Isolated configuration and evidence directory.
        monkeypatch (pytest.MonkeyPatch): Scoped expected-bundle replacement.
    """
    manifest: dict[str, Any] = {
        "bundle_id": "synthetic-bundle", "files": {"checkpoint": {"sha256": "a" * 64}},
        "runtime": {"source_revision": "c" * 40, "validated_device": "cpu"},
    }
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    manifest_bytes = json.dumps(manifest).encode()
    (bundle / "manifest.json").write_bytes(manifest_bytes)
    monkeypatch.setattr(http_lifecycle_evidence, "inspect_bundle", Mock(return_value=manifest))
    output = tmp_path / "saved-lifecycle"
    output.mkdir()
    report = {
        "schema_version": "1.0.0", "status": "passed", "bundle_id": manifest["bundle_id"],
        "expected_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "checkpoint_sha256": "a" * 64, "expected_runtime": deepcopy(manifest["runtime"]),
        "identity_scope": "advertised_bundle_and_checkpoint_only",
        "cases": [{"name": name, "expected_status": status, "actual_status": status, "passed": True}
                  for name, status in CASES],
        "request_count": 12, "maximum_requests": 12, "completed_cases": 11,
        "failure_code": None, "failed_case": None,
        "server_reported_integrity": {"state_sha256": "b" * 64, "evaluation_mode": True,
                                      "gradients_created": False, "weights_unchanged": True},
        "automatic_retries": 0, "planned_owner_cancellation_passed": True,
        "automatic_cleanup_requests": 0, "sensor_events_submitted": 0,
        "prediction_epochs_requested": 0,
    }
    (output / "report.json").write_text(json.dumps(report))
    config = tmp_path / "lifecycle.yaml"
    config.write_text(yaml.safe_dump({
        "base_url": "http://127.0.0.1:8000", "bundle_dir": "bundle",
        "output_dir": "saved-lifecycle", "request_timeout_seconds": 10,
        "max_response_bytes": 4096, "session_id": "synthetic-lifecycle",
    }))
    return config


def report_path(config: Path) -> Path:
    """Find the saved report selected by a synthetic audit configuration.

    Args:
        config (Path): Temporary operator configuration.
    """
    return HTTPServiceAuditConfig.load(config).output_dir / "report.json"


def read_report(config: Path) -> dict[str, Any]:
    """Decode the synthetic report for a controlled mutation.

    Args:
        config (Path): Temporary operator configuration.
    """
    return json.loads(report_path(config).read_text())


def write_report(config: Path, report: dict[str, Any]) -> None:
    """Replace only test-owned saved evidence.

    Args:
        config (Path): Temporary operator configuration.
        report (dict[str, Any]): Synthetic audit report to serialize.
    """
    report_path(config).write_text(json.dumps(report))


def test_verification_is_read_only_and_returns_original_claims(
    lifecycle_evidence_config: Path, forbid_execution: dict[str, Mock],
) -> None:
    """Keep exact report bytes and expose only saved aggregate claims.

    Args:
        lifecycle_evidence_config (Path): Complete synthetic evidence.
        forbid_execution (dict[str, Mock]): Scoped network and model guards.
    """
    path = report_path(lifecycle_evidence_config)
    before = path.read_bytes()
    expected = read_report(lifecycle_evidence_config)
    verifier = HTTPLifecycleEvidence(lifecycle_evidence_config)
    assert verifier.verify() == expected
    assert verifier.settings.output_dir == path.parent
    assert path.read_bytes() == before
    assert set(entry.name for entry in path.parent.iterdir()) == {"report.json"}
    for guard in forbid_execution.values():
        guard.assert_not_called()


@pytest.mark.parametrize("field,value", [
    ("schema_version", "2.0.0"), ("status", "failed"), ("status", None),
    ("expected_manifest_sha256", "d" * 64), ("bundle_id", "another-bundle"),
    ("checkpoint_sha256", "e" * 64), ("expected_runtime", {}),
    ("identity_scope", "remote_executable_attested"), ("failure_code", "error"),
    ("failed_case", "owner_cancel"), ("request_count", 13), ("request_count", 12.0),
    ("maximum_requests", 13), ("completed_cases", 10), ("automatic_retries", True),
    ("automatic_retries", 1), ("automatic_cleanup_requests", 1),
    ("sensor_events_submitted", 1), ("prediction_epochs_requested", 1),
    ("planned_owner_cancellation_passed", 1), ("planned_owner_cancellation_passed", False),
    ("session_token", "PRIVATE"),
])
def test_report_mismatches_are_rejected(
    lifecycle_evidence_config: Path, field: str, value: Any,
) -> None:
    """Reject wrong identity, scope, types, counters, failures, and extra fields.

    Args:
        lifecycle_evidence_config (Path): Complete synthetic evidence.
        field (str): Saved report field to replace or add.
        value (Any): Invalid replacement value.
    """
    report = read_report(lifecycle_evidence_config)
    report[field] = value
    write_report(lifecycle_evidence_config, report)
    with pytest.raises(ValueError, match="invalid or incompatible"):
        HTTPLifecycleEvidence(lifecycle_evidence_config).verify()


@pytest.mark.parametrize("case", ["missing", "extra", "reordered", "duplicate", "not_list",
                                  "bad_shape", "status_float", "status_bool", "status_wrong",
                                  "expected_wrong", "name_wrong", "passed_int", "passed_false",
                                  "response_body"])
def test_invalid_saved_cases_are_rejected(lifecycle_evidence_config: Path, case: str) -> None:
    """Reject forged saved cases even when no external file hash is available.

    Args:
        lifecycle_evidence_config (Path): Complete synthetic evidence.
        case (str): Controlled invalid case mutation.
    """
    report = read_report(lifecycle_evidence_config)
    cases = report["cases"]
    if case == "missing":
        cases.pop()
    elif case == "extra":
        cases.append(deepcopy(cases[-1]))
    elif case == "reordered":
        cases.reverse()
    elif case == "duplicate":
        cases[1] = deepcopy(cases[0])
    elif case == "not_list":
        report["cases"] = {}
    elif case == "bad_shape":
        cases[0] = []
    elif case == "status_float":
        cases[0]["actual_status"] = 200.0
    elif case == "status_bool":
        cases[0]["actual_status"] = True
    elif case == "status_wrong":
        cases[0]["actual_status"] = 409
    elif case == "expected_wrong":
        cases[0]["expected_status"] = 409
    elif case == "name_wrong":
        cases[0]["name"] = "PRIVATE"
    elif case == "passed_int":
        cases[0]["passed"] = 1
    elif case == "passed_false":
        cases[0]["passed"] = False
    else:
        cases[0]["body"] = {"session_token": "PRIVATE"}
    write_report(lifecycle_evidence_config, report)
    with pytest.raises(ValueError, match="invalid or incompatible"):
        HTTPLifecycleEvidence(lifecycle_evidence_config).verify()


@pytest.mark.parametrize("field,value", [
    ("state_sha256", "G" * 64), ("state_sha256", "b" * 63), ("state_sha256", None),
    ("evaluation_mode", 1), ("evaluation_mode", False), ("gradients_created", 0),
    ("gradients_created", True), ("weights_unchanged", 1), ("weights_unchanged", False),
    ("private_field", "PRIVATE"),
])
def test_invalid_integrity_claims_are_rejected(
    lifecycle_evidence_config: Path, field: str, value: Any,
) -> None:
    """Validate the recovery claim's exact shape, hash, and strict boolean flags.

    Args:
        lifecycle_evidence_config (Path): Complete synthetic evidence.
        field (str): Integrity field to replace or add.
        value (Any): Invalid replacement value.
    """
    report = read_report(lifecycle_evidence_config)
    report["server_reported_integrity"][field] = value
    write_report(lifecycle_evidence_config, report)
    with pytest.raises(ValueError, match="invalid or incompatible"):
        HTTPLifecycleEvidence(lifecycle_evidence_config).verify()


@pytest.mark.parametrize("payload", [b'[]', b'{}', b'null', b'\xff', b'{"status":NaN}',
                                     b'{"status":"passed","status":"failed"}'])
def test_malformed_report_json_is_rejected(lifecycle_evidence_config: Path, payload: bytes) -> None:
    """Reject invalid encodings, duplicate keys, nonfinite values, and wrong JSON shapes.

    Args:
        lifecycle_evidence_config (Path): Complete synthetic evidence.
        payload (bytes): Invalid report bytes.
    """
    report_path(lifecycle_evidence_config).write_bytes(payload)
    with pytest.raises(ValueError, match="invalid or incompatible"):
        HTTPLifecycleEvidence(lifecycle_evidence_config).verify()


def test_report_size_is_bounded(lifecycle_evidence_config: Path) -> None:
    """Reject an otherwise valid report padded past sixty-four kibibytes.

    Args:
        lifecycle_evidence_config (Path): Complete synthetic evidence.
    """
    path = report_path(lifecycle_evidence_config)
    path.write_bytes(path.read_bytes() + b" " * 65536)
    with pytest.raises(ValueError, match="invalid or incompatible"):
        HTTPLifecycleEvidence(lifecycle_evidence_config).verify()


@pytest.mark.parametrize("case", ["missing_report", "missing_directory", "extra_file", "extra_dir",
                                  "report_directory", "linked_report",
                                  "linked_output", "linked_parent"])
def test_evidence_paths_are_exact_and_unlinked(lifecycle_evidence_config: Path, case: str) -> None:
    """Reject missing, unrelated, nonregular, and linked saved evidence paths.

    Args:
        lifecycle_evidence_config (Path): Complete synthetic evidence.
        case (str): Controlled invalid filesystem layout.
    """
    path = report_path(lifecycle_evidence_config)
    if case == "missing_report":
        path.unlink()
    elif case == "missing_directory":
        path.unlink()
        path.parent.rmdir()
    elif case == "extra_file":
        (path.parent / "extra.txt").write_text("PRIVATE")
    elif case == "extra_dir":
        (path.parent / "extra").mkdir()
    elif case == "report_directory":
        path.unlink()
        path.mkdir()
    elif case == "linked_report":
        target = path.parent.parent / "real-report.json"
        path.rename(target)
        path.symlink_to(target)
    else:
        settings = yaml.safe_load(lifecycle_evidence_config.read_text())
        if case == "linked_output":
            target = path.parent.with_name("actual-output")
            path.parent.rename(target)
            path.parent.symlink_to(target, target_is_directory=True)
        else:
            link = path.parent.parent / "linked-parent"
            link.symlink_to(path.parent.parent, target_is_directory=True)
            settings["output_dir"] = str(link / path.parent.name)
            lifecycle_evidence_config.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="invalid or incompatible"):
        HTTPLifecycleEvidence(lifecycle_evidence_config).verify()


@pytest.mark.parametrize("case", ["bundle_bytes", "missing_field", "integrity_not_dict"])
def test_incomplete_or_changed_evidence_is_rejected(
    lifecycle_evidence_config: Path, case: str,
) -> None:
    """Reject changed expected metadata or incomplete saved claims.

    Args:
        lifecycle_evidence_config (Path): Complete synthetic evidence.
        case (str): Controlled invalid identity or report shape.
    """
    report = read_report(lifecycle_evidence_config)
    if case == "bundle_bytes":
        bundle = HTTPServiceAuditConfig.load(lifecycle_evidence_config).bundle_dir
        manifest = bundle / "manifest.json"
        manifest.write_text(manifest.read_text() + " ")
    elif case == "missing_field":
        del report["request_count"]
        write_report(lifecycle_evidence_config, report)
    else:
        report["server_reported_integrity"] = []
        write_report(lifecycle_evidence_config, report)
    with pytest.raises(ValueError, match="invalid or incompatible"):
        HTTPLifecycleEvidence(lifecycle_evidence_config).verify()


def test_current_transport_settings_do_not_attest_historical_origin(
    lifecycle_evidence_config: Path,
) -> None:
    """Permit inspection without pretending the old format saved an origin or session identifier.

    Args:
        lifecycle_evidence_config (Path): Complete synthetic evidence.
    """
    settings = yaml.safe_load(lifecycle_evidence_config.read_text())
    settings.update(base_url="http://localhost:9000", session_id="different-current-id",
                    request_timeout_seconds=1)
    lifecycle_evidence_config.write_text(yaml.safe_dump(settings))
    report = HTTPLifecycleEvidence(lifecycle_evidence_config).verify()
    assert report["status"] == "passed" and "base_url" not in report and "session_id" not in report


def test_inspector_failure_is_sanitized(
    lifecycle_evidence_config: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Suppress arbitrary local inspector contents in the exposed exception.

    Args:
        lifecycle_evidence_config (Path): Complete synthetic evidence.
        monkeypatch (pytest.MonkeyPatch): Scoped inspector failure replacement.
    """
    monkeypatch.setattr(http_lifecycle_evidence, "inspect_bundle",
                        Mock(side_effect=ValueError("PRIVATE")))
    with pytest.raises(ValueError) as caught:
        HTTPLifecycleEvidence(lifecycle_evidence_config).verify()
    assert "PRIVATE" not in str(caught.value)
    assert caught.value.__suppress_context__ is True


def test_cli_verifies_without_writing(
    lifecycle_evidence_config: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """Expose a read-only CLI with an explicitly limited saved-claims message.

    Args:
        lifecycle_evidence_config (Path): Complete synthetic evidence.
        caplog (pytest.LogCaptureFixture): Operational log capture.
    """
    caplog.set_level("INFO")
    before = report_path(lifecycle_evidence_config).read_bytes()
    main(["--config", str(lifecycle_evidence_config)])
    assert "saved claims only" in caplog.text
    assert report_path(lifecycle_evidence_config).read_bytes() == before


def test_cli_failure_has_no_payload_content(
    lifecycle_evidence_config: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """Return a nonzero exit without reflecting invalid report contents.

    Args:
        lifecycle_evidence_config (Path): Complete synthetic evidence.
        caplog (pytest.LogCaptureFixture): Operational log capture.
    """
    report_path(lifecycle_evidence_config).write_text('{"session_token":"PRIVATE"}')
    with pytest.raises(SystemExit) as caught:
        main(["--config", str(lifecycle_evidence_config)])
    assert caught.value.code == 1 and "PRIVATE" not in caplog.text
