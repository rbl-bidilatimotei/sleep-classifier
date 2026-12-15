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

from sleep_classifier import http_idle_evidence
from sleep_classifier.bundle_runtime import RuntimeIdentity
from sleep_classifier.http_idle_evidence import HTTPIdleEvidence
from sleep_classifier.http_idle_expiry_audit import HTTPIdleAuditConfig

CASES = (
    ("start", 200), ("wrong_owner_rejected_during_idle", 403), ("post_idle_readiness", 200),
    ("expired_owner_rejected", 409), ("recovery_start", 200), ("recovery_finish", 200),
)


def make_idle_report(
    manifest: dict[str, Any], manifest_bytes: bytes, service_bytes: bytes,
) -> dict[str, Any]:
    """Build complete synthetic version-1.1 claims against selected expected source bytes.

    Args:
        manifest (dict[str, Any]): Shared synthetic bundle metadata.
        manifest_bytes (bytes): Exact expected manifest-file bytes.
        service_bytes (bytes): Exact declared short-idle service settings.
    """
    return {
        "schema_version": "1.1.0", "status": "passed", "bundle_id": manifest["bundle_id"],
        "expected_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "checkpoint_sha256": manifest["files"]["checkpoint"]["sha256"],
        "expected_runtime": deepcopy(manifest["runtime"]),
        "identity_scope": "advertised_bundle_and_checkpoint_only",
        "service_config_sha256": hashlib.sha256(service_bytes).hexdigest(),
        "service_configuration_scope": "declared_local_configuration_only",
        "cases": [{"name": name, "expected_status": status, "actual_status": status, "passed": True}
                  for name, status in CASES],
        "request_count": 7, "maximum_requests": 7, "completed_cases": 6,
        "failure_code": None, "failed_case": None,
        "timing": {
            "declared_idle_timeout_seconds": 3.0, "planned_probe_offset_seconds": 1.0,
            "planned_readiness_offset_seconds": 3.5, "wrong_owner_request_start_seconds": 1.0,
            "wrong_owner_response_end_seconds": 1.01,
            "post_idle_readiness_request_start_seconds": 3.5,
            "post_idle_readiness_response_end_seconds": 3.505,
            "expired_owner_request_start_seconds": 3.506,
            "expired_owner_response_end_seconds": 3.51,
            "earliest_possible_refreshed_deadline_seconds": 4.0,
            "observed_wait_seconds": 3.49, "readiness_window_valid": True,
            "expiry_response_window_valid": True, "timing_window_valid": True,
        },
        "server_reported_integrity": {"state_sha256": "b" * 64, "evaluation_mode": True,
                                      "gradients_created": False, "weights_unchanged": True},
        "automatic_retries": 0, "automatic_cleanup_requests": 0, "sensor_events_submitted": 0,
        "prediction_epochs_requested": 0, "scope": "observed_expiry_under_declared_timeout",
    }


@pytest.fixture(autouse=True)
def forbid_execution(monkeypatch: pytest.MonkeyPatch) -> dict[str, Mock]:
    """Forbid live HTTP construction, model restoration, and local runtime execution gates.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped execution guards.
    """
    guards = {name: Mock(side_effect=AssertionError("Offline verifier executed a service"))
              for name in ("http", "weights", "runtime")}
    monkeypatch.setattr(httpx, "Client", guards["http"])
    monkeypatch.setattr(torch, "load", guards["weights"])
    monkeypatch.setattr(RuntimeIdentity, "verify", guards["runtime"])
    return guards


@pytest.fixture
def idle_evidence_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide complete saved claims with a shared metadata-only expected-bundle boundary.

    Args:
        tmp_path (Path): Temporary configuration and evidence parent.
        monkeypatch (pytest.MonkeyPatch): Scoped metadata-inspection replacement.
    """
    manifest: dict[str, Any] = {
        "bundle_id": "synthetic-bundle", "files": {"checkpoint": {"sha256": "a" * 64}},
        "runtime": {"source_revision": "c" * 40, "validated_device": "cpu"},
    }
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    manifest_bytes = json.dumps(manifest).encode()
    (bundle / "manifest.json").write_bytes(manifest_bytes)
    monkeypatch.setattr(http_idle_evidence, "inspect_bundle", Mock(return_value=manifest))
    service = {"bundle_dir": "/bundle", "max_buffered_events": 8192,
               "max_epochs_per_event": 128, "max_line_bytes": 4096,
               "max_session_events": 2000000, "idle_timeout_seconds": 3}
    service_bytes = yaml.safe_dump(service).encode()
    (tmp_path / "service.yaml").write_bytes(service_bytes)
    output = tmp_path / "saved-idle"
    output.mkdir()
    report = make_idle_report(manifest, manifest_bytes, service_bytes)
    (output / "report.json").write_text(json.dumps(report))
    config = tmp_path / "idle.yaml"
    config.write_text(yaml.safe_dump({
        "base_url": "http://127.0.0.1:8001", "bundle_dir": "bundle",
        "service_config": "service.yaml", "output_dir": "saved-idle",
        "request_timeout_seconds": 2, "max_response_bytes": 4096,
        "session_id": "synthetic-idle",
    }))
    return config


def report_path(config: Path) -> Path:
    """Resolve the synthetic saved report without constructing the verifier.

    Args:
        config (Path): Selected synthetic audit configuration.
    """
    return HTTPIdleAuditConfig.load(config).output_dir / "report.json"


def read_report(config: Path) -> dict[str, Any]:
    """Decode test-owned claims for a deliberate mutation.

    Args:
        config (Path): Selected synthetic audit configuration.
    """
    return json.loads(report_path(config).read_text())


def write_report(config: Path, report: dict[str, Any]) -> None:
    """Replace only test-owned saved claims without changing source settings.

    Args:
        config (Path): Selected synthetic audit configuration.
        report (dict[str, Any]): Mutated synthetic claims.
    """
    report_path(config).write_text(json.dumps(report))


def test_verification_is_read_only(
    idle_evidence_config: Path, forbid_execution: dict[str, Mock],
) -> None:
    """Verify complete claims without touching bytes or executing services.

    Args:
        idle_evidence_config (Path): Complete saved synthetic evidence.
        forbid_execution (dict[str, Mock]): Explicit execution boundary guards.
    """
    paths = [path for path in idle_evidence_config.parent.rglob("*") if path.is_file()]
    before = {path: path.read_bytes() for path in paths}
    expected = read_report(idle_evidence_config)
    verifier = HTTPIdleEvidence(idle_evidence_config)
    assert verifier.verify() == expected
    assert verifier.service_settings.idle_timeout_seconds == 3
    assert {path: path.read_bytes() for path in paths} == before
    for guard in forbid_execution.values():
        guard.assert_not_called()


@pytest.mark.parametrize("field,value", [
    ("schema_version", "1.0.0"), ("schema_version", "1.2.0"), ("status", "failed"),
    ("expected_manifest_sha256", "0" * 64), ("bundle_id", "other"),
    ("checkpoint_sha256", "0" * 64), ("expected_runtime", {}), ("identity_scope", "attested"),
    ("service_config_sha256", "0" * 64), ("service_configuration_scope", "remote_attested"),
    ("scope", "live_ready"), ("failure_code", "error"), ("failed_case", "expired_owner_rejected"),
])
def test_mismatched_identity_or_scope_is_rejected(
    idle_evidence_config: Path, field: str, value: Any,
) -> None:
    """Reject claims that lack the selected successful identity or declared-only scope.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
        field (str): Top-level field to replace.
        value (Any): Invalid identity or scope value.
    """
    report = read_report(idle_evidence_config)
    report[field] = value
    write_report(idle_evidence_config, report)
    with pytest.raises(ValueError, match="invalid or incompatible"):
        HTTPIdleEvidence(idle_evidence_config).verify()


@pytest.mark.parametrize("field", [
    "request_count", "maximum_requests", "completed_cases", "automatic_retries",
    "automatic_cleanup_requests", "sensor_events_submitted", "prediction_epochs_requested",
])
@pytest.mark.parametrize("invalid", [True, 1.0, -1, None])
def test_counts_require_exact_integer_values(
    idle_evidence_config: Path, field: str, invalid: Any,
) -> None:
    """Reject wrong or ambiguous counter values rather than trusting a passed flag.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
        field (str): Selected bounded counter.
        invalid (Any): Wrong type or value.
    """
    report = read_report(idle_evidence_config)
    report[field] = invalid
    write_report(idle_evidence_config, report)
    with pytest.raises(ValueError):
        HTTPIdleEvidence(idle_evidence_config).verify()


@pytest.mark.parametrize("case", [
    "missing", "order", "name", "expected", "actual", "passed", "extra",
])
def test_case_contract_is_strict(idle_evidence_config: Path, case: str) -> None:
    """Reject incomplete, reordered, altered, or credential-bearing case records.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
        case (str): Deliberate fixed-case violation.
    """
    report = read_report(idle_evidence_config)
    cases = report["cases"]
    if case == "missing":
        cases.pop()
    elif case == "order":
        cases.reverse()
    elif case == "name":
        cases[0]["name"] = "other"
    elif case == "expected":
        cases[0]["expected_status"] = 200.0
    elif case == "actual":
        cases[0]["actual_status"] = True
    elif case == "passed":
        cases[0]["passed"] = 1
    else:
        cases[0]["session_token"] = "PRIVATE"
    write_report(idle_evidence_config, report)
    with pytest.raises(ValueError):
        HTTPIdleEvidence(idle_evidence_config).verify()


@pytest.mark.parametrize("field,value", [
    ("expired_owner_response_end_seconds", 4.0), ("expired_owner_response_end_seconds", 4.1),
    ("expired_owner_response_end_seconds", None), ("declared_idle_timeout_seconds", 4.0),
    ("wrong_owner_request_start_seconds", True), ("observed_wait_seconds", 100.0),
    ("readiness_window_valid", 1), ("expiry_response_window_valid", False),
    ("timing_window_valid", False), ("planned_probe_offset_seconds", float("nan")),
])
def test_invalid_timing_cannot_be_rehashed_into_success(
    idle_evidence_config: Path, field: str, value: Any,
) -> None:
    """Reject invalid saved timing even when all other report bytes are coherent.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
        field (str): Selected response-window field.
        value (Any): Invalid timing claim.
    """
    report = read_report(idle_evidence_config)
    report["timing"][field] = value
    write_report(idle_evidence_config, report)
    with pytest.raises(ValueError):
        HTTPIdleEvidence(idle_evidence_config).verify()


@pytest.mark.parametrize("field,value", [
    ("state_sha256", "invalid"), ("weights_unchanged", 1),
    ("evaluation_mode", False), ("gradients_created", 0),
])
def test_integrity_claim_types_are_strict(
    idle_evidence_config: Path, field: str, value: Any,
) -> None:
    """Reject malformed recovery integrity without claiming independent attestation.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
        field (str): Integrity field to mutate.
        value (Any): Unsupported type or value.
    """
    report = read_report(idle_evidence_config)
    report["server_reported_integrity"][field] = value
    write_report(idle_evidence_config, report)
    with pytest.raises(ValueError):
        HTTPIdleEvidence(idle_evidence_config).verify()


@pytest.mark.parametrize("section", ["report", "timing", "integrity"])
def test_extra_fields_are_rejected(idle_evidence_config: Path, section: str) -> None:
    """Keep arbitrary payloads, headers, and owner credentials outside accepted evidence.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
        section (str): Report object to extend.
    """
    report = read_report(idle_evidence_config)
    selected = report if section == "report" else report[
        "timing" if section == "timing" else "server_reported_integrity"
    ]
    selected["session_token"] = "PRIVATE"
    write_report(idle_evidence_config, report)
    with pytest.raises(ValueError) as caught:
        HTTPIdleEvidence(idle_evidence_config).verify()
    assert "PRIVATE" not in str(caught.value) and caught.value.__suppress_context__ is True


def test_changed_service_file_cannot_rebind_cached_timeout(idle_evidence_config: Path) -> None:
    """Reject a selected service file changed after constructor parsing, even if its hash is forged.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
    """
    verifier = HTTPIdleEvidence(idle_evidence_config)
    service = verifier.settings.service_config
    settings = yaml.safe_load(service.read_text())
    settings["idle_timeout_seconds"] = 4
    service.write_text(yaml.safe_dump(settings))
    report = read_report(idle_evidence_config)
    report["service_config_sha256"] = hashlib.sha256(service.read_bytes()).hexdigest()
    write_report(idle_evidence_config, report)
    with pytest.raises(ValueError):
        verifier.verify()


def test_current_service_timeout_must_match_saved_timing(idle_evidence_config: Path) -> None:
    """Reject rehashed settings whose declared TTL disagrees with the historical timing fields.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
    """
    settings = HTTPIdleAuditConfig.load(idle_evidence_config)
    service = yaml.safe_load(settings.service_config.read_text())
    service["idle_timeout_seconds"] = 4
    settings.service_config.write_text(yaml.safe_dump(service))
    report = read_report(idle_evidence_config)
    report["service_config_sha256"] = hashlib.sha256(
        settings.service_config.read_bytes(),
    ).hexdigest()
    write_report(idle_evidence_config, report)
    with pytest.raises(ValueError):
        HTTPIdleEvidence(idle_evidence_config).verify()


def test_configuration_drift_after_selection_is_rejected(idle_evidence_config: Path) -> None:
    """Prevent stale selected paths or transport settings from silently changing during review.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
    """
    verifier = HTTPIdleEvidence(idle_evidence_config)
    settings = yaml.safe_load(idle_evidence_config.read_text())
    settings["base_url"] = "http://localhost:9000"
    idle_evidence_config.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError):
        verifier.verify()


def test_new_current_origin_does_not_attest_a_historical_origin(idle_evidence_config: Path) -> None:
    """Permit a new selection without pretending the old report captured its HTTP origin.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
    """
    settings = yaml.safe_load(idle_evidence_config.read_text())
    settings.update(base_url="http://localhost:9000", session_id="different-current-id")
    idle_evidence_config.write_text(yaml.safe_dump(settings))
    report = HTTPIdleEvidence(idle_evidence_config).verify()
    assert "base_url" not in report and "session_id" not in report


@pytest.mark.parametrize("section", ["config", "service", "report"])
def test_file_bounds_are_enforced(idle_evidence_config: Path, section: str) -> None:
    """Reject oversized selected files before unbounded parsing.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
        section (str): Selected bounded source.
    """
    settings = HTTPIdleAuditConfig.load(idle_evidence_config)
    path = {"config": idle_evidence_config, "service": settings.service_config,
            "report": settings.output_dir / "report.json"}[section]
    path.write_bytes(b" " * 65537)
    with pytest.raises(ValueError):
        HTTPIdleEvidence(idle_evidence_config).verify()


@pytest.mark.parametrize("section", ["config", "service", "report", "output", "bundle", "manifest"])
def test_linked_sources_are_rejected(idle_evidence_config: Path, section: str) -> None:
    """Reject links before path normalization can hide the chosen evidence boundary.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
        section (str): Selected file or directory replaced with a link.
    """
    settings = HTTPIdleAuditConfig.load(idle_evidence_config)
    path = {"config": idle_evidence_config, "service": settings.service_config,
            "report": settings.output_dir / "report.json", "output": settings.output_dir,
            "bundle": settings.bundle_dir,
            "manifest": settings.bundle_dir / "manifest.json"}[section]
    target = path.with_name(path.name + "-original")
    path.rename(target)
    path.symlink_to(target, target_is_directory=target.is_dir())
    with pytest.raises(ValueError):
        HTTPIdleEvidence(idle_evidence_config).verify()


@pytest.mark.parametrize("change", [
    "extra_file", "missing_report", "duplicate_json", "invalid_utf8",
])
def test_invalid_saved_directory_is_rejected(idle_evidence_config: Path, change: str) -> None:
    """Reject unrelated directory contents or malformed report encoding.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
        change (str): Selected evidence-boundary failure.
    """
    path = report_path(idle_evidence_config)
    if change == "extra_file":
        (path.parent / "extra.txt").write_text("PRIVATE")
    elif change == "missing_report":
        path.unlink()
    elif change == "duplicate_json":
        path.write_text('{"status":"passed","status":"failed"}')
    else:
        path.write_bytes(b"\xff")
    with pytest.raises(ValueError):
        HTTPIdleEvidence(idle_evidence_config).verify()


def test_non_cpu_expected_bundle_is_rejected(
    idle_evidence_config: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a changed expected backend without asking about GPU availability.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
        monkeypatch (pytest.MonkeyPatch): Scoped inspector replacement.
    """
    manifest = json.loads((HTTPIdleAuditConfig.load(idle_evidence_config).bundle_dir
                           / "manifest.json").read_text())
    manifest["runtime"]["validated_device"] = "mps"
    monkeypatch.setattr(http_idle_evidence, "inspect_bundle", Mock(return_value=manifest))
    with pytest.raises(ValueError):
        HTTPIdleEvidence(idle_evidence_config).verify()


def test_inspector_failure_is_sanitized(
    idle_evidence_config: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Suppress arbitrary inspector messages from the exposed saved-claims error.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
        monkeypatch (pytest.MonkeyPatch): Scoped inspector failure replacement.
    """
    monkeypatch.setattr(http_idle_evidence, "inspect_bundle",
                        Mock(side_effect=ValueError("PRIVATE")))
    with pytest.raises(ValueError) as caught:
        HTTPIdleEvidence(idle_evidence_config).verify()
    assert "PRIVATE" not in str(caught.value) and caught.value.__suppress_context__ is True


def test_invalid_service_yaml_is_sanitized(idle_evidence_config: Path) -> None:
    """Normalize declared-service parser failures before exposing any YAML contents.

    Args:
        idle_evidence_config (Path): Complete synthetic evidence.
    """
    service = HTTPIdleAuditConfig.load(idle_evidence_config).service_config
    service.write_text("PRIVATE: [")
    with pytest.raises(ValueError) as caught:
        HTTPIdleEvidence(idle_evidence_config)
    assert "PRIVATE" not in str(caught.value) and caught.value.__suppress_context__ is True


def test_parsed_service_must_match_captured_bytes(
    idle_evidence_config: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a loader result that could come from a transiently replaced service file.

    Args:
        idle_evidence_config (Path): Complete saved synthetic evidence.
        monkeypatch (pytest.MonkeyPatch): Scoped service-parser replacement.
    """
    from dataclasses import replace

    from sleep_classifier.service_config import ServiceConfig

    settings = HTTPIdleAuditConfig.load(idle_evidence_config)
    selected = replace(ServiceConfig.load(settings.service_config), idle_timeout_seconds=4)
    monkeypatch.setattr(ServiceConfig, "load", Mock(return_value=selected))
    with pytest.raises(ValueError):
        HTTPIdleEvidence(idle_evidence_config)


def test_parsed_audit_selection_must_match_captured_bytes(
    idle_evidence_config: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject stale parsed settings even when the configuration file reverts to its original bytes.

    Args:
        idle_evidence_config (Path): Complete saved synthetic evidence.
        monkeypatch (pytest.MonkeyPatch): Scoped audit-parser replacement.
    """
    from dataclasses import replace

    selected = replace(HTTPIdleAuditConfig.load(idle_evidence_config), session_id="stale-selection")
    monkeypatch.setattr(HTTPIdleAuditConfig, "load", Mock(return_value=selected))
    with pytest.raises(ValueError):
        HTTPIdleEvidence(idle_evidence_config)
