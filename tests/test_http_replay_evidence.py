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
from test_http_replay import MetadataInspector
from test_http_replay_validation import _events, _manifest, _record

from sleep_classifier import http_replay_evidence
from sleep_classifier.bundle_runtime import RuntimeIdentity
from sleep_classifier.http_replay import HTTPReplayConfig
from sleep_classifier.http_replay_evidence import HTTPReplayEvidence, HTTPReplayRunPlan, main


@pytest.fixture(autouse=True)
def forbid_execution(monkeypatch: pytest.MonkeyPatch) -> dict[str, Mock]:
    """Forbid HTTP clients, model deserialization, and runtime execution checks.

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
def evidence_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create complete synthetic saved evidence and a metadata-only bundle inspector.

    Args:
        tmp_path (Path): Temporary configuration and evidence directory.
        monkeypatch (pytest.MonkeyPatch): Scoped metadata-inspection replacement.
    """
    manifest = _manifest()
    manifest["runtime"] = {"source_revision": "c" * 40, "validated_device": "cpu"}
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    manifest_bytes = json.dumps(manifest).encode()
    (bundle / "manifest.json").write_bytes(manifest_bytes)
    monkeypatch.setattr(http_replay_evidence, "inspect_bundle", MetadataInspector(manifest))
    events = _events()
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    records = [_record("session_started"), _record("prediction"), _record("session_finished")]
    output = tmp_path / "saved"
    output.mkdir()
    responses = "".join(json.dumps(record) + "\n" for record in records).encode()
    (output / "responses.jsonl").write_bytes(responses)
    report = {
        "schema_version": "1.0.0", "status": "passed", "bundle_id": manifest["bundle_id"],
        "expected_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "checkpoint_sha256": manifest["files"]["checkpoint"]["sha256"],
        "expected_runtime": deepcopy(manifest["runtime"]), "declared_device": "cpu",
        "identity_scope": "advertised_bundle_and_checkpoint_only",
        "input_events_sha256": hashlib.sha256(json.dumps(
            events, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode()).hexdigest(),
        "input_events": len(events), "accepted_events": len(events), "response_records": 3,
        "responses_file": "responses.jsonl",
        "responses_sha256": hashlib.sha256(responses).hexdigest(),
        "request_timeout_seconds": 10, "predicted_epochs": 1, "skipped_epochs": 0,
        "server_reported_integrity": deepcopy(records[-1]["integrity"]), "error": None,
        "automatic_retries": 0, "failed_event_sequence": None,
        "observed_bundle_match": True, "observed_checkpoint_match": True,
    }
    (output / "report.json").write_text(json.dumps(report))
    config = tmp_path / "replay.yaml"
    config.write_text(yaml.safe_dump({
        "base_url": "http://127.0.0.1:8000", "events_path": "events.jsonl", "bundle_dir": "bundle",
        "output_dir": "saved", "request_timeout_seconds": 10, "max_events": 100,
        "max_line_bytes": 4096, "max_response_bytes": 4096,
    }))
    return config


def _report(config: Path) -> dict[str, Any]:
    """Read the synthetic report selected by a test configuration.

    Args:
        config (Path): Temporary replay configuration.
    """
    settings = HTTPReplayConfig.load(config)
    return json.loads((settings.output_dir / "report.json").read_text())


def _write_report(config: Path, changes: dict[str, Any]) -> None:
    """Replace selected synthetic report fields for a failure case.

    Args:
        config (Path): Temporary replay configuration.
        changes (dict[str, Any]): Fields to replace or add.
    """
    report = _report(config)
    report.update(changes)
    settings = HTTPReplayConfig.load(config)
    (settings.output_dir / "report.json").write_text(json.dumps(report))


def _records(config: Path) -> list[dict[str, Any]]:
    """Read the synthetic output records before a controlled mutation.

    Args:
        config (Path): Temporary replay configuration.
    """
    settings = HTTPReplayConfig.load(config)
    lines = (settings.output_dir / "responses.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def _write_records(config: Path, records: list[dict[str, Any]]) -> None:
    """Rewrite synthetic records and refresh their digest to test semantic validation.

    Args:
        config (Path): Temporary replay configuration.
        records (list[dict[str, Any]]): Replacement saved protocol records.
    """
    settings = HTTPReplayConfig.load(config)
    data = "".join(json.dumps(record) + "\n" for record in records).encode()
    (settings.output_dir / "responses.jsonl").write_bytes(data)
    _write_report(config, {"responses_sha256": hashlib.sha256(data).hexdigest()})


def test_verification_is_read_only_without_service_execution(
    evidence_config: Path, forbid_execution: dict[str, Mock],
) -> None:
    """Validate complete evidence without writes, HTTP clients, or a matching local runtime.

    Args:
        evidence_config (Path): Complete synthetic evidence and metadata inspector.
        forbid_execution (dict[str, Mock]): Execution guards installed before verification.
    """
    files = [path for path in evidence_config.parent.rglob("*") if path.is_file()]
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in files}
    assert HTTPReplayEvidence(evidence_config).verify() == _report(evidence_config)
    verified = HTTPReplayEvidence(evidence_config).verify()
    assert verified["expected_runtime"]["source_revision"] == "c" * 40
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in files} == before
    for guard in forbid_execution.values():
        guard.assert_not_called()


@pytest.mark.parametrize("changes", [
    {"status": "failed"}, {"schema_version": "2.0.0"}, {"unknown": "private-value"},
    {"error": "private-value"}, {"accepted_events": 3}, {"input_events": 5},
    {"input_events": 4.0}, {"input_events": True}, {"response_records": 3.0},
    {"predicted_epochs": True}, {"skipped_epochs": -1}, {"automatic_retries": 1},
    {"automatic_retries": False}, {"failed_event_sequence": 0}, {"observed_bundle_match": 1},
    {"observed_checkpoint_match": False}, {"request_timeout_seconds": True},
    {"request_timeout_seconds": float("nan")}, {"request_timeout_seconds": 61},
    {"responses_file": "../secret"}, {"identity_scope": "attested_remote_runtime"},
    {"expected_manifest_sha256": "0" * 64}, {"checkpoint_sha256": "0" * 64},
    {"bundle_id": "wrong"}, {"declared_device": "mps"}, {"expected_runtime": {}},
    {"input_events_sha256": "0" * 64}, {"responses_sha256": "0" * 64},
    {"server_reported_integrity": None},
    {"server_reported_integrity": {"state_sha256": "b" * 64, "weights_unchanged": 1,
                                   "evaluation_mode": True, "gradients_created": False}},
])
def test_report_mismatches_are_rejected_without_reflecting_contents(
    evidence_config: Path, changes: dict[str, Any],
) -> None:
    """Reject incompatible reports before permitting cached evidence reuse.

    Args:
        evidence_config (Path): Complete synthetic evidence.
        changes (dict[str, Any]): Invalid report-field replacement.
    """
    _write_report(evidence_config, changes)
    with pytest.raises(ValueError) as error:
        HTTPReplayEvidence(evidence_config).verify()
    assert str(error.value) == "Saved HTTP acceptance evidence is invalid or incompatible"
    assert error.value.__suppress_context__ is True


@pytest.mark.parametrize("case", [
    "missing_start", "missing_finish", "duplicate_start", "after_finish", "unknown_field",
    "participant", "bundle", "checkpoint", "classes", "time", "available", "watermark",
    "probability", "stage", "summary_count", "summary_integrity", "float_counter",
])
def test_rehashed_invalid_records_are_rejected(evidence_config: Path, case: str) -> None:
    """Check record semantics even when altered bytes have a refreshed response digest.

    Args:
        evidence_config (Path): Complete synthetic evidence.
        case (str): Controlled record mutation.
    """
    records = _records(evidence_config)
    if case == "missing_start":
        records.pop(0)
    elif case == "missing_finish":
        records.pop()
    elif case == "duplicate_start":
        records.insert(1, deepcopy(records[0]))
    elif case == "after_finish":
        records.append(deepcopy(records[1]))
    elif case == "unknown_field":
        records[1]["session_token"] = "private-value"
    elif case in {"participant", "bundle"}:
        records[1][case + "_id"] = "wrong"
    elif case == "checkpoint":
        records[0]["checkpoint_sha256"] = "0" * 64
    elif case == "classes":
        records[0]["class_names"].reverse()
    elif case in {"time", "available", "watermark"}:
        fields = {"time": "time", "available": "available_at", "watermark": "watermark_at_emission"}
        field = fields[case]
        records[1][field] += 1
    elif case == "probability":
        records[1]["probabilities"] = [0.1, 0.1, 0.1, 0.1]
    elif case == "stage":
        records[1]["stage"] = "REM"
    elif case == "summary_count":
        records[-1]["predicted_epochs"] = 2
        records[-1]["emitted_epochs"] = 2
    elif case == "summary_integrity":
        records[-1]["integrity"]["state_sha256"] = "0" * 64
    else:
        records[-1]["predicted_epochs"] = 1.0
    _write_records(evidence_config, records)
    with pytest.raises(ValueError):
        HTTPReplayEvidence(evidence_config).verify()


@pytest.mark.parametrize("case", ["report", "responses", "extra_file", "output_file", "empty"])
def test_incomplete_or_unexpected_output_is_not_reused(evidence_config: Path, case: str) -> None:
    """Keep damaged output blocked instead of replacing it or starting a network retry.

    Args:
        evidence_config (Path): Complete synthetic evidence.
        case (str): Missing or unexpected evidence component.
    """
    output = HTTPReplayConfig.load(evidence_config).output_dir
    if case == "extra_file":
        (output / "unexpected").write_text("private-value")
    elif case in {"empty", "output_file"}:
        for path in output.iterdir():
            path.unlink()
        if case == "output_file":
            output.rmdir()
            output.write_text("private-value")
    else:
        (output / ("report.json" if case == "report" else "responses.jsonl")).unlink()
    with pytest.raises(ValueError):
        HTTPReplayRunPlan(evidence_config).prepare()


@pytest.mark.parametrize("target", [
    "report.json", "responses.jsonl", "directory", "ancestor", "events",
])
def test_linked_evidence_is_rejected(evidence_config: Path, target: str) -> None:
    """Reject symlinks before following saved evidence or selected input paths.

    Args:
        evidence_config (Path): Complete synthetic evidence.
        target (str): Symlink location to introduce.
    """
    settings = HTTPReplayConfig.load(evidence_config)
    if target == "ancestor":
        alias = evidence_config.parent / "alias"
        alias.symlink_to(evidence_config.parent, target_is_directory=True)
        config = yaml.safe_load(evidence_config.read_text())
        config["output_dir"] = "alias/saved"
        evidence_config.write_text(yaml.safe_dump(config))
    elif target == "directory":
        destination = settings.output_dir.with_name("actual")
        settings.output_dir.rename(destination)
        settings.output_dir.symlink_to(destination, target_is_directory=True)
    else:
        path = settings.events_path if target == "events" else settings.output_dir / target
        destination = path.with_suffix(".original")
        path.rename(destination)
        path.symlink_to(destination)
    with pytest.raises(ValueError):
        HTTPReplayEvidence(evidence_config).verify()


def test_new_inputs_and_bundle_metadata_block_reuse(evidence_config: Path) -> None:
    """Bind cached results to original input events and exact manifest bytes.

    Args:
        evidence_config (Path): Complete synthetic evidence.
    """
    settings = HTTPReplayConfig.load(evidence_config)
    original = settings.events_path.read_bytes()
    settings.events_path.write_bytes(original.replace(b'"demo"', b'"other"'))
    with pytest.raises(ValueError):
        HTTPReplayEvidence(evidence_config).verify()
    settings.events_path.write_bytes(original)
    manifest = settings.bundle_dir / "manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        HTTPReplayEvidence(evidence_config).verify()


@pytest.mark.parametrize("case", [
    "report_limit", "line_limit", "bad_json", "duplicate",
])
def test_reader_bounds_and_strict_json(evidence_config: Path, case: str) -> None:
    """Reject oversized or malformed evidence before treating it as reusable output.

    Args:
        evidence_config (Path): Complete synthetic evidence.
        case (str): Byte-bound or strict-decoding failure.
    """
    settings = HTTPReplayConfig.load(evidence_config)
    if case == "report_limit":
        (settings.output_dir / "report.json").write_bytes(b" " * 65537)
    elif case == "line_limit":
        (settings.output_dir / "responses.jsonl").write_bytes(b" " * (4096 * 8 + 1))
    elif case == "bad_json":
        (settings.output_dir / "report.json").write_bytes(b"\xff")
    else:
        path = settings.output_dir / "report.json"
        path.write_text(path.read_text().replace('"status": "passed"',
                                                '"status": "passed", "status": "passed"'))
    with pytest.raises(ValueError):
        HTTPReplayEvidence(evidence_config).verify()


def test_run_plan_reuses_only_verified_completed_evidence(evidence_config: Path) -> None:
    """Distinguish verified reuse from a fresh run without changing either destination.

    Args:
        evidence_config (Path): Complete synthetic evidence.
    """
    report = _report(evidence_config)
    assert HTTPReplayRunPlan(evidence_config, reuse_verified=True).prepare() == {
        "action": "reuse", "report": report,
    }
    with pytest.raises(FileExistsError):
        HTTPReplayRunPlan(evidence_config, reuse_verified=False).prepare()
    settings = yaml.safe_load(evidence_config.read_text())
    settings["output_dir"] = "fresh"
    evidence_config.write_text(yaml.safe_dump(settings))
    assert HTTPReplayRunPlan(evidence_config).prepare() == {"action": "run", "report": None}
    assert not (evidence_config.parent / "fresh").exists()


def test_historical_timeout_and_endpoint_are_not_remote_attestation(evidence_config: Path) -> None:
    """Accept unchanged evidence when only future transport settings differ.

    Args:
        evidence_config (Path): Complete synthetic evidence.
    """
    settings = yaml.safe_load(evidence_config.read_text())
    settings.update(base_url="http://127.0.0.1:9000", request_timeout_seconds=20)
    evidence_config.write_text(yaml.safe_dump(settings))
    report = HTTPReplayEvidence(evidence_config).verify()
    assert report["request_timeout_seconds"] == 10
    assert report["identity_scope"] == "advertised_bundle_and_checkpoint_only"


def test_cli_is_read_only_and_returns_nonzero_for_invalid_evidence(evidence_config: Path) -> None:
    """Expose offline validation without requiring an execution opt-in or writing output.

    Args:
        evidence_config (Path): Complete synthetic evidence.
    """
    main(["--config", str(evidence_config)])
    _write_report(evidence_config, {"status": "failed"})
    with pytest.raises(SystemExit) as error:
        main(["--config", str(evidence_config)])
    assert error.value.code == 1


def test_saved_serialization_expansion_preserves_wire_limit(evidence_config: Path) -> None:
    """Accept saved ASCII-escaped records that expand valid compact UTF-8 wire replies.

    Args:
        evidence_config (Path): Complete synthetic evidence and metadata inspector.
    """
    settings = HTTPReplayConfig.load(evidence_config)
    manifest = http_replay_evidence.inspect_bundle.manifest
    manifest["bundle_id"] = "é" * 128
    manifest_bytes = json.dumps(manifest).encode()
    (settings.bundle_dir / "manifest.json").write_bytes(manifest_bytes)
    records = _records(evidence_config)
    for record in records:
        record["bundle_id"] = manifest["bundle_id"]
    _write_records(evidence_config, records)
    _write_report(evidence_config, {
        "bundle_id": manifest["bundle_id"],
        "expected_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    })
    wire_sizes = [len(json.dumps({
        "session_token": "owner", "next_sequence": index + 1, "records": [record],
    }, ensure_ascii=False, separators=(",", ":")).encode()) for index, record in enumerate(records)]
    wire_limit = max(wire_sizes)
    saved_lines = (settings.output_dir / "responses.jsonl").read_bytes().splitlines(True)
    largest_saved_line = max(len(line) for line in saved_lines)
    assert largest_saved_line > wire_limit
    config = yaml.safe_load(evidence_config.read_text())
    config["max_response_bytes"] = wire_limit
    evidence_config.write_text(yaml.safe_dump(config))
    assert HTTPReplayEvidence(evidence_config).verify()["status"] == "passed"
    assert HTTPReplayConfig.load(evidence_config).max_response_bytes == wire_limit


def test_response_reader_enforces_total_storage_limit(evidence_config: Path) -> None:
    """Stop cumulative JSONL reads even when every individual line fits its storage bound.

    Args:
        evidence_config (Path): Complete synthetic evidence.
    """
    settings = HTTPReplayConfig.load(evidence_config)
    path = settings.output_dir / "responses.jsonl"
    line = b"{}" + b" " * 4093 + b"\n"
    path.write_bytes(line * 801)
    reader = http_replay_evidence._SavedResponseReader(path, settings)
    with pytest.raises(ValueError, match="byte limits"):
        list(reader.records())
    assert reader.count == 800
