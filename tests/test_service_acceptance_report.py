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
from test_http_replay_evidence import evidence_config as evidence_config

from sleep_classifier import http_lifecycle_evidence, service_acceptance_report
from sleep_classifier.bundle_runtime import RuntimeIdentity
from sleep_classifier.http_replay import HTTPReplayConfig
from sleep_classifier.service_acceptance_report import (
    ServiceAcceptanceConfig,
    ServiceAcceptanceReport,
    _bounded_digest,
    main,
)


@pytest.fixture(autouse=True)
def forbid_execution(monkeypatch: pytest.MonkeyPatch) -> dict[str, Mock]:
    """Forbid live transport, checkpoint deserialization, and local runtime execution gates.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped guard replacements.
    """
    guards = {name: Mock(side_effect=AssertionError("Offline builder executed a service"))
              for name in ("http", "weights", "runtime")}
    monkeypatch.setattr(httpx, "Client", guards["http"])
    monkeypatch.setattr(torch, "load", guards["weights"])
    monkeypatch.setattr(RuntimeIdentity, "verify", guards["runtime"])
    return guards


@pytest.fixture
def acceptance_config(evidence_config: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Pair complete replay and lifecycle reports against the same synthetic expected bundle.

    Args:
        evidence_config (Path): Complete saved replay fixture with metadata-only inspection.
        monkeypatch (pytest.MonkeyPatch): Scoped expected-bundle inspector replacements.
    """
    replay = HTTPReplayConfig.load(evidence_config)
    manifest_bytes = (replay.bundle_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    inspector = Mock(return_value=deepcopy(manifest))
    monkeypatch.setattr(http_lifecycle_evidence, "inspect_bundle", inspector)
    monkeypatch.setattr(service_acceptance_report, "inspect_bundle", inspector)
    output = evidence_config.parent / "lifecycle-saved"
    output.mkdir()
    names = [
        ("start", 200), ("competing_start_rejected", 409), ("wrong_owner_finish_rejected", 403),
        ("future_sequence_rejected", 409), ("stale_sequence_rejected", 409),
        ("wrong_owner_cancel_rejected", 403), ("future_cancel_sequence_rejected", 409),
        ("owner_cancel", 200), ("former_owner_rejected", 409), ("recovery_start", 200),
        ("recovery_finish", 200),
    ]
    report = {
        "schema_version": "1.0.0", "status": "passed", "bundle_id": manifest["bundle_id"],
        "expected_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "checkpoint_sha256": manifest["files"]["checkpoint"]["sha256"],
        "expected_runtime": deepcopy(manifest["runtime"]),
        "identity_scope": "advertised_bundle_and_checkpoint_only",
        "cases": [{"name": name, "expected_status": status, "actual_status": status, "passed": True}
                  for name, status in names],
        "request_count": 12, "maximum_requests": 12, "completed_cases": 11,
        "failure_code": None, "failed_case": None,
        "server_reported_integrity": {"state_sha256": "b" * 64, "evaluation_mode": True,
                                      "gradients_created": False, "weights_unchanged": True},
        "automatic_retries": 0, "planned_owner_cancellation_passed": True,
        "automatic_cleanup_requests": 0, "sensor_events_submitted": 0,
        "prediction_epochs_requested": 0,
    }
    (output / "report.json").write_text(json.dumps(report))
    lifecycle = evidence_config.parent / "lifecycle.yaml"
    lifecycle.write_text(yaml.safe_dump({
        "base_url": "http://127.0.0.1:8000", "bundle_dir": "bundle",
        "output_dir": "lifecycle-saved", "request_timeout_seconds": 10,
        "max_response_bytes": 4096, "session_id": "synthetic-audit",
    }))
    config = evidence_config.parent / "acceptance.yaml"
    config.write_text(yaml.safe_dump({
        "replay_config": evidence_config.name, "lifecycle_config": lifecycle.name,
        "output_dir": "acceptance-output",
    }))
    return config


def source_files(config: Path) -> dict[Path, tuple[bytes, int]]:
    """Capture source contents and modification times before a read-only operation.

    Args:
        config (Path): Temporary acceptance configuration inside the fixture directory.
    """
    return {path: (path.read_bytes(), path.stat().st_mtime_ns)
            for path in config.parent.rglob("*") if path.is_file()}


def update_yaml(path: Path, changes: dict[str, Any]) -> None:
    """Apply a controlled configuration mutation.

    Args:
        path (Path): Temporary YAML file.
        changes (dict[str, Any]): Settings to replace or add.
    """
    settings = yaml.safe_load(path.read_text())
    settings.update(changes)
    path.write_text(yaml.safe_dump(settings))


def test_build_is_read_only_deterministic_and_metadata_only(
    acceptance_config: Path, forbid_execution: dict[str, Mock],
) -> None:
    """Verify actual saved-report semantics without contacting or restoring their service.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
        forbid_execution (dict[str, Mock]): Explicit forbidden execution boundaries.
    """
    before = source_files(acceptance_config)
    experiment = ServiceAcceptanceReport(acceptance_config)
    report = experiment.build()
    assert report == experiment.build()
    assert report["scope"] == "saved_evaluation_evidence_only"
    assert report["bundle"]["bundle_id"] == "synthetic"
    assert report["bundle"]["backend_validation"] is None
    assert report["replay"]["predicted_epochs"] == 1
    assert report["lifecycle"]["completed_cases"] == 11
    assert report["provenance"]["expected_manifest_sha256"] == report["bundle"]["manifest_sha256"]
    assert report["provenance"]["replay_responses_sha256"]
    assert source_files(acceptance_config) == before
    assert not experiment.settings.output_dir.exists()
    assert str(acceptance_config.parent) not in json.dumps(report)
    assert "session_token" not in json.dumps(report)
    for guard in forbid_execution.values():
        guard.assert_not_called()


def test_run_publishes_two_files_without_changing_sources(acceptance_config: Path) -> None:
    """Publish the validated JSON and HTML together into a fresh private destination.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
    """
    before = source_files(acceptance_config)
    experiment = ServiceAcceptanceReport(acceptance_config)
    expected = experiment.build()
    result = experiment.run()
    assert result == experiment.settings.output_dir / "report.json"
    assert json.loads(result.read_text()) == expected
    assert {path.name for path in result.parent.iterdir()} == {"report.json", "index.html"}
    assert "synthetic" in (result.parent / "index.html").read_text()
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in before} == before
    assert result.stat().st_mode & 0o022 == 0
    assert result.parent.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("field,value", [
    ("status", "failed"), ("accepted_events", 3), ("responses_sha256", "0" * 64),
    ("input_events_sha256", "0" * 64),
])
def test_corrupt_real_replay_evidence_prevents_publication(
    acceptance_config: Path, field: str, value: Any,
) -> None:
    """Reject corrupt completed-report claims through the real replay verifier.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
        field (str): Replay report field to replace.
        value (Any): Invalid replacement value.
    """
    experiment = ServiceAcceptanceReport(acceptance_config)
    path = experiment.replay.settings.output_dir / "report.json"
    report = json.loads(path.read_text())
    report[field] = value
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        experiment.run()
    assert not experiment.settings.output_dir.exists()


def test_corrupt_real_lifecycle_evidence_prevents_publication(acceptance_config: Path) -> None:
    """Require lifecycle semantics even when the report still claims overall success.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
    """
    experiment = ServiceAcceptanceReport(acceptance_config)
    path = experiment.lifecycle.settings.output_dir / "report.json"
    report = json.loads(path.read_text())
    report["cases"][0]["actual_status"] = 500
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        experiment.run()
    assert not experiment.settings.output_dir.exists()


def test_mismatched_verified_bundle_reports_are_rejected(acceptance_config: Path) -> None:
    """Reject independently successful provider claims that refer to different bundles.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
    """
    experiment = ServiceAcceptanceReport(acceptance_config)
    original = experiment.lifecycle.verify()
    original["bundle_id"] = "different"
    experiment.lifecycle.verify = Mock(return_value=original)
    with pytest.raises(ValueError):
        experiment.build()


def test_manifest_mismatch_is_rejected_after_provider_verification(
    acceptance_config: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind provider claims to a fresh expected metadata inspection.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
        monkeypatch (pytest.MonkeyPatch): Scoped fresh-inspection replacement.
    """
    experiment = ServiceAcceptanceReport(acceptance_config)
    original = json.loads((experiment.replay.settings.bundle_dir / "manifest.json").read_text())
    original["bundle_id"] = "different"
    monkeypatch.setattr(service_acceptance_report, "inspect_bundle", Mock(return_value=original))
    with pytest.raises(ValueError):
        experiment.build()


def test_existing_output_is_not_replaced(acceptance_config: Path) -> None:
    """Preserve a completed output even when the operator explicitly requests another write.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
    """
    experiment = ServiceAcceptanceReport(acceptance_config)
    result = experiment.run()
    before = result.read_bytes()
    with pytest.raises(FileExistsError):
        experiment.run()
    assert result.read_bytes() == before


@pytest.mark.parametrize("output", ["bundle/new-report", "saved/new-report", "lifecycle-saved", ".",
                                    "replay.yaml/new-report", "events.jsonl/new-report"])
def test_source_overlapping_output_is_rejected(acceptance_config: Path, output: str) -> None:
    """Keep generated reports outside every selected immutable source location.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
        output (str): Unsafe destination relative to the config directory.
    """
    update_yaml(acceptance_config, {"output_dir": output})
    before = source_files(acceptance_config)
    with pytest.raises((ValueError, FileExistsError)):
        ServiceAcceptanceReport(acceptance_config).run()
    assert source_files(acceptance_config) == before


@pytest.mark.parametrize("changes", [
    {"extra": 1}, {"replay_config": ""}, {"lifecycle_config": []}, {"output_dir": None},
])
def test_invalid_config_is_rejected(acceptance_config: Path, changes: dict[str, Any]) -> None:
    """Reject unsupported or ambiguous report path settings.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
        changes (dict[str, Any]): Invalid configuration mutations.
    """
    update_yaml(acceptance_config, changes)
    with pytest.raises(ValueError):
        ServiceAcceptanceConfig.load(acceptance_config)


def test_changed_config_is_rejected_after_selection(acceptance_config: Path) -> None:
    """Prevent a selected experiment from silently using stale path settings.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
    """
    experiment = ServiceAcceptanceReport(acceptance_config)
    update_yaml(experiment.settings.replay_config, {"request_timeout_seconds": 20})
    with pytest.raises(ValueError):
        experiment.build()


class SourceChangingRenderer:
    """Change source evidence after verification but before attempted publication."""

    def __init__(self, report: dict[str, Any], source: Path) -> None:
        """Retain the selected source file for one controlled race.

        Args:
            report (dict[str, Any]): Verified report accepted by the renderer API.
            source (Path): Temporary source file to mutate.
        """
        self.source = source


    def render(self) -> str:
        """Mutate the selected source without creating any published output."""
        self.source.write_bytes(self.source.read_bytes() + b" ")
        return "<html></html>"


class RendererFactory:
    """Create source-changing renderers without a nested test function."""

    def __init__(self, source: Path) -> None:
        """Retain the selected source file for renderer creation.

        Args:
            source (Path): Temporary source file to mutate.
        """
        self.source = source


    def __call__(self, report: dict[str, Any]) -> SourceChangingRenderer:
        """Create one controlled race at the renderer boundary.

        Args:
            report (dict[str, Any]): Verified report passed to the renderer.
        """
        return SourceChangingRenderer(report, self.source)


def test_source_change_after_render_blocks_publication(
    acceptance_config: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recheck source byte identities immediately before exclusive publication.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
        monkeypatch (pytest.MonkeyPatch): Scoped renderer replacement.
    """
    experiment = ServiceAcceptanceReport(acceptance_config)
    source = experiment.lifecycle.settings.output_dir / "report.json"
    monkeypatch.setattr(service_acceptance_report, "ServiceAcceptanceHTML", RendererFactory(source))
    with pytest.raises(ValueError):
        experiment.run()
    assert not experiment.settings.output_dir.exists()
    assert not list(experiment.settings.output_dir.parent.glob(".service-acceptance-*"))


@pytest.mark.parametrize("source_name", [
    "replay.yaml", "bundle/manifest.json", "saved/responses.jsonl",
])
def test_symlinked_sources_are_rejected(acceptance_config: Path, source_name: str) -> None:
    """Reject links instead of resolving them into an unverified source location.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
        source_name (str): Selected source path to replace with a symlink.
    """
    source = acceptance_config.parent / source_name
    original = source.with_name(source.name + ".original")
    source.rename(original)
    source.symlink_to(original)
    with pytest.raises(ValueError):
        ServiceAcceptanceReport(acceptance_config).build()


def test_bounded_hash_rejects_oversize_sources(tmp_path: Path) -> None:
    """Enforce the streamed byte cap without retaining unbounded source contents.

    Args:
        tmp_path (Path): Temporary oversized source directory.
    """
    path = tmp_path / "oversized"
    path.write_bytes(b"abcde")
    with pytest.raises(ValueError):
        _bounded_digest(path, 4)
    assert _bounded_digest(path, 5) == hashlib.sha256(b"abcde").hexdigest()


def test_cli_requires_explicit_write_opt_in(acceptance_config: Path) -> None:
    """Keep artifact generation behind an explicit command-line operation flag.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
    """
    with pytest.raises(SystemExit) as caught:
        main(["--config", str(acceptance_config)])
    assert caught.value.code == 2
    main(["--config", str(acceptance_config), "--run"])
    assert (acceptance_config.parent / "acceptance-output/report.json").exists()


class CompetingRenderer:
    """Reserve the selected destination after the builder's initial output check."""

    def __init__(self, report: dict[str, Any], destination: Path) -> None:
        """Retain the destination for one simulated competing publisher.

        Args:
            report (dict[str, Any]): Verified report accepted by the renderer API.
            destination (Path): Temporary report destination to reserve.
        """
        self.destination = destination


    def render(self) -> str:
        """Publish a foreign marker before the builder attempts exclusive publication."""
        self.destination.mkdir(parents=True)
        (self.destination / "foreign-marker").write_text("preserve")
        return "<html></html>"


class CompetingRendererFactory:
    """Create a competing renderer without nested test functions."""

    def __init__(self, destination: Path) -> None:
        """Retain the selected fresh destination.

        Args:
            destination (Path): Temporary report destination to reserve.
        """
        self.destination = destination


    def __call__(self, report: dict[str, Any]) -> CompetingRenderer:
        """Create a renderer that reserves the output before publication.

        Args:
            report (dict[str, Any]): Verified report passed to the renderer.
        """
        return CompetingRenderer(report, self.destination)


def test_concurrent_output_reservation_is_not_overwritten(
    acceptance_config: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep exclusive publication effective after a competing output appears.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
        monkeypatch (pytest.MonkeyPatch): Scoped competing renderer replacement.
    """
    experiment = ServiceAcceptanceReport(acceptance_config)
    destination = experiment.settings.output_dir
    monkeypatch.setattr(service_acceptance_report, "ServiceAcceptanceHTML",
                        CompetingRendererFactory(destination))
    with pytest.raises(FileExistsError):
        experiment.run()
    assert {path.name for path in destination.iterdir()} == {"foreign-marker"}
    assert (destination / "foreign-marker").read_text() == "preserve"
    assert not list(destination.parent.glob(".service-acceptance-*"))


def test_symlinked_destination_parent_is_rejected(acceptance_config: Path) -> None:
    """Reject publication through a linked parent before creating generated artifacts.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
    """
    actual = acceptance_config.parent / "actual-parent"
    actual.mkdir()
    alias = acceptance_config.parent / "linked-parent"
    alias.symlink_to(actual, target_is_directory=True)
    update_yaml(acceptance_config, {"output_dir": "linked-parent/result"})
    with pytest.raises(ValueError):
        ServiceAcceptanceReport(acceptance_config).run()
    assert list(actual.iterdir()) == []


def test_contradictory_valid_state_claims_block_consolidation(acceptance_config: Path) -> None:
    """Reject differing fixed-state claims even when both standalone reports remain valid.

    Args:
        acceptance_config (Path): Complete paired saved evidence.
    """
    experiment = ServiceAcceptanceReport(acceptance_config)
    lifecycle_path = experiment.lifecycle.settings.output_dir / "report.json"
    lifecycle = json.loads(lifecycle_path.read_text())
    lifecycle["server_reported_integrity"]["state_sha256"] = "d" * 64
    lifecycle_path.write_text(json.dumps(lifecycle))
    replay_claim = experiment.replay.verify()["server_reported_integrity"]
    lifecycle_claim = experiment.lifecycle.verify()["server_reported_integrity"]
    assert replay_claim["state_sha256"] != lifecycle_claim["state_sha256"]
    with pytest.raises(ValueError):
        experiment.build()
    assert not experiment.settings.output_dir.exists()
