import hashlib
import json
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import yaml
from test_http_idle_evidence import make_idle_report
from test_http_replay_evidence import evidence_config as evidence_config
from test_service_acceptance_report import (
    RendererFactory,
    source_files,
    update_yaml,
)
from test_service_acceptance_report import (
    acceptance_config as acceptance_config,
)
from test_service_acceptance_report import (
    forbid_execution as forbid_execution,
)

from sleep_classifier import http_idle_evidence, service_acceptance_report
from sleep_classifier.http_replay import HTTPReplayConfig
from sleep_classifier.service_acceptance_report import (
    ServiceAcceptanceConfig,
    ServiceAcceptanceReport,
)


@pytest.fixture
def acceptance_idle_config(acceptance_config: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Add strict idle evidence against the existing paired fixture's exact manifest.

    Args:
        acceptance_config (Path): Complete saved replay and lifecycle fixture.
        monkeypatch (pytest.MonkeyPatch): Scoped metadata-inspection replacement.
    """
    settings = yaml.safe_load(acceptance_config.read_text())
    replay_path = acceptance_config.parent / settings["replay_config"]
    replay = HTTPReplayConfig.load(replay_path)
    manifest_bytes = (replay.bundle_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    monkeypatch.setattr(http_idle_evidence, "inspect_bundle", Mock(return_value=deepcopy(manifest)))

    service_path = acceptance_config.parent / "service-idle.yaml"
    service = {"bundle_dir": "/bundle", "max_buffered_events": 8192,
               "max_epochs_per_event": 128, "max_line_bytes": 4096,
               "max_session_events": 2000000, "idle_timeout_seconds": 3}
    service_path.write_text(yaml.safe_dump(service))
    output = acceptance_config.parent / "idle-saved"
    output.mkdir()
    report = make_idle_report(manifest, manifest_bytes, service_path.read_bytes())
    (output / "report.json").write_text(json.dumps(report))
    idle_path = acceptance_config.parent / "idle.yaml"
    idle_path.write_text(yaml.safe_dump({
        "base_url": "http://127.0.0.1:8001", "bundle_dir": "bundle",
        "service_config": service_path.name, "output_dir": output.name,
        "request_timeout_seconds": 2, "max_response_bytes": 4096,
        "session_id": "synthetic-idle",
    }))
    settings.update(idle_config=idle_path.name, output_dir="acceptance-idle-output")
    config = acceptance_config.parent / "acceptance-idle.yaml"
    config.write_text(yaml.safe_dump(settings))
    return config


def test_idle_summary_is_read_only_and_bound_to_shared_identity(
    acceptance_idle_config: Path, forbid_execution: dict[str, Mock],
) -> None:
    """Verify optional expiry evidence without model restoration, HTTP, or source changes.

    Args:
        acceptance_idle_config (Path): Complete matching saved evidence.
        forbid_execution (dict[str, Mock]): Explicit prohibited execution boundaries.
    """
    before = source_files(acceptance_idle_config)
    experiment = ServiceAcceptanceReport(acceptance_idle_config)
    report = experiment.build()
    assert report == experiment.build()
    assert report["schema_version"] == "1.1.0"
    assert report["idle_expiry"]["completed_cases"] == 6
    assert report["idle_expiry"]["request_count"] == 7
    assert report["idle_expiry"]["timing"]["timing_window_valid"] is True
    assert (report["idle_expiry"]["server_reported_integrity"]
            == report["replay"]["server_reported_integrity"])
    assert experiment.idle is not None
    idle_report_path = experiment.idle.settings.output_dir / "report.json"
    assert (report["provenance"]["idle_report_sha256"]
            == hashlib.sha256(idle_report_path.read_bytes()).hexdigest())
    assert (report["provenance"]["idle_service_config_sha256"]
            == report["idle_expiry"]["service_config_sha256"])
    assert source_files(acceptance_idle_config) == before
    assert not experiment.settings.output_dir.exists()
    assert str(acceptance_idle_config.parent) not in json.dumps(report)
    assert "session_token" not in json.dumps(report)
    for guard in forbid_execution.values():
        guard.assert_not_called()


def test_legacy_config_ignores_unselected_idle_evidence(
    acceptance_config: Path, acceptance_idle_config: Path,
) -> None:
    """Keep the old three-path mode independent of the optional evidence family.

    Args:
        acceptance_config (Path): Original replay/lifecycle selection.
        acceptance_idle_config (Path): Optional idle selection sharing those original sources.
    """
    legacy = ServiceAcceptanceReport(acceptance_config)
    before = legacy.build()
    assert legacy.settings.idle_config is None and legacy.idle is None
    assert before["schema_version"] == "1.0.0" and "idle_expiry" not in before
    idle = ServiceAcceptanceReport(acceptance_idle_config)
    assert idle.idle is not None
    (idle.idle.settings.output_dir / "report.json").write_text('{"status":"failed"}')
    assert legacy.build() == before


@pytest.mark.parametrize("value", [None, "", False, [], {}])
def test_idle_path_requires_an_explicit_nonempty_string(
    acceptance_idle_config: Path, value: Any,
) -> None:
    """Reject ambiguous optional values instead of silently selecting legacy mode.

    Args:
        acceptance_idle_config (Path): Complete matching saved evidence.
        value (Any): Invalid explicit optional path value.
    """
    update_yaml(acceptance_idle_config, {"idle_config": value})
    with pytest.raises(ValueError):
        ServiceAcceptanceConfig.load(acceptance_idle_config)


@pytest.mark.parametrize("field,value", [
    ("status", "failed"), ("schema_version", "1.0.0"), ("completed_cases", 5),
    ("expected_manifest_sha256", "0" * 64),
])
def test_invalid_idle_report_prevents_publication(
    acceptance_idle_config: Path, field: str, value: Any,
) -> None:
    """Pass optional evidence through its real strict verifier before any output write.

    Args:
        acceptance_idle_config (Path): Complete matching saved evidence.
        field (str): Saved idle report field to replace.
        value (Any): Invalid replacement value.
    """
    experiment = ServiceAcceptanceReport(acceptance_idle_config)
    assert experiment.idle is not None
    path = experiment.idle.settings.output_dir / "report.json"
    report = json.loads(path.read_text())
    report[field] = value
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        experiment.run()
    assert not experiment.settings.output_dir.exists()


def test_invalid_decisive_timing_prevents_publication(acceptance_idle_config: Path) -> None:
    """Reject a timing claim even when the edited file still declares a successful audit.

    Args:
        acceptance_idle_config (Path): Complete matching saved evidence.
    """
    experiment = ServiceAcceptanceReport(acceptance_idle_config)
    assert experiment.idle is not None
    path = experiment.idle.settings.output_dir / "report.json"
    report = json.loads(path.read_text())
    report["timing"]["expired_owner_response_end_seconds"] = 100.0
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        experiment.build()
    assert not experiment.settings.output_dir.exists()


@pytest.mark.parametrize("field,value", [
    ("bundle_id", "other"), ("checkpoint_sha256", "0" * 64),
    ("expected_manifest_sha256", "0" * 64),
])
def test_independently_verified_idle_identity_must_match(
    acceptance_idle_config: Path, field: str, value: Any,
) -> None:
    """Match every selected report even when its provider returns a successful object.

    Args:
        acceptance_idle_config (Path): Complete matching saved evidence.
        field (str): Identity field returned by the idle verifier.
        value (Any): Contradictory verified-provider value.
    """
    experiment = ServiceAcceptanceReport(acceptance_idle_config)
    assert experiment.idle is not None
    report = experiment.idle.verify()
    report[field] = value
    experiment.idle.verify = Mock(return_value=report)
    with pytest.raises(ValueError):
        experiment.build()


def test_idle_fixed_state_claim_must_match_other_reports(acceptance_idle_config: Path) -> None:
    """Reject individually valid idle evidence that claims another unchanged model state.

    Args:
        acceptance_idle_config (Path): Complete matching saved evidence.
    """
    experiment = ServiceAcceptanceReport(acceptance_idle_config)
    assert experiment.idle is not None
    path = experiment.idle.settings.output_dir / "report.json"
    report = json.loads(path.read_text())
    report["server_reported_integrity"]["state_sha256"] = "d" * 64
    path.write_text(json.dumps(report))
    assert (experiment.idle.verify()["server_reported_integrity"]
            != experiment.replay.verify()["server_reported_integrity"])
    with pytest.raises(ValueError):
        experiment.run()
    assert not experiment.settings.output_dir.exists()


@pytest.mark.parametrize("selection", ["config", "service"])
def test_idle_settings_drift_is_rejected(
    acceptance_idle_config: Path, selection: str,
) -> None:
    """Reject selected settings changed after construction rather than using cached TTL values.

    Args:
        acceptance_idle_config (Path): Complete matching saved evidence.
        selection (str): Optional client or declared service settings to mutate.
    """
    experiment = ServiceAcceptanceReport(acceptance_idle_config)
    assert experiment.idle is not None and experiment.settings.idle_config is not None
    path = (experiment.settings.idle_config if selection == "config"
            else experiment.idle.settings.service_config)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        experiment.build()


@pytest.mark.parametrize("output", ["idle-saved/new", "idle.yaml/new", "service-idle.yaml/new"])
def test_idle_source_destinations_are_protected(acceptance_idle_config: Path, output: str) -> None:
    """Keep optional source directories and selected files outside generated output.

    Args:
        acceptance_idle_config (Path): Complete matching saved evidence.
        output (str): Unsafe destination relative to the selected config.
    """
    update_yaml(acceptance_idle_config, {"output_dir": output})
    before = source_files(acceptance_idle_config)
    with pytest.raises((ValueError, FileExistsError)):
        ServiceAcceptanceReport(acceptance_idle_config).run()
    assert source_files(acceptance_idle_config) == before


@pytest.mark.parametrize("selection", ["report", "service"])
def test_idle_source_change_during_render_blocks_publication(
    acceptance_idle_config: Path, monkeypatch: pytest.MonkeyPatch, selection: str,
) -> None:
    """Recheck optional source digests immediately before atomic output publication.

    Args:
        acceptance_idle_config (Path): Complete matching saved evidence.
        monkeypatch (pytest.MonkeyPatch): Scoped renderer replacement.
        selection (str): Optional source file to mutate during rendering.
    """
    experiment = ServiceAcceptanceReport(acceptance_idle_config)
    assert experiment.idle is not None
    source = (experiment.idle.settings.output_dir / "report.json" if selection == "report"
              else experiment.idle.settings.service_config)
    monkeypatch.setattr(service_acceptance_report, "ServiceAcceptanceHTML", RendererFactory(source))
    with pytest.raises(ValueError):
        experiment.run()
    assert not experiment.settings.output_dir.exists()
    assert not list(experiment.settings.output_dir.parent.glob(".service-acceptance-*"))


def test_idle_publication_is_atomic_and_immutable(acceptance_idle_config: Path) -> None:
    """Publish the extended report without replacing either source or completed output.

    Args:
        acceptance_idle_config (Path): Complete matching saved evidence.
    """
    experiment = ServiceAcceptanceReport(acceptance_idle_config)
    before = source_files(acceptance_idle_config)
    result = experiment.run()
    assert json.loads(result.read_text())["schema_version"] == "1.1.0"
    assert {path.name for path in result.parent.iterdir()} == {"report.json", "index.html"}
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in before} == before
    published = result.read_bytes()
    with pytest.raises(FileExistsError):
        experiment.run()
    assert result.read_bytes() == published


def test_separate_matching_idle_bundle_is_a_protected_source(acceptance_idle_config: Path) -> None:
    """Protect an independently located bundle copy selected only by the optional verifier.

    Args:
        acceptance_idle_config (Path): Complete matching saved evidence.
    """
    initial = ServiceAcceptanceReport(acceptance_idle_config)
    assert initial.idle is not None and initial.settings.idle_config is not None
    separate = acceptance_idle_config.parent / "separate-idle-bundle"
    shutil.copytree(initial.idle.settings.bundle_dir, separate)
    update_yaml(initial.settings.idle_config, {"bundle_dir": separate.name})
    update_yaml(acceptance_idle_config, {"output_dir": separate.name + "/generated"})
    experiment = ServiceAcceptanceReport(acceptance_idle_config)
    assert experiment.build()["schema_version"] == "1.1.0"
    before = source_files(acceptance_idle_config)
    with pytest.raises(ValueError):
        experiment.run()
    assert source_files(acceptance_idle_config) == before
