from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from test_http_replay_evidence import evidence_config as evidence_config
from test_service_acceptance_report import acceptance_config as acceptance_config
from test_service_acceptance_report import forbid_execution as forbid_execution

from sleep_classifier import service_acceptance_report
from sleep_classifier.acceptance_handoff import pack_handoff, verify_handoff
from sleep_classifier.service_acceptance_report import ServiceAcceptanceReport


def test_zip_cli_matches_the_two_step_export(
    acceptance_config: Path, tmp_path: Path, forbid_execution: dict[str, Mock],
) -> None:
    """Compare direct ZIP publication and the existing directory and pack workflow.

    Args:
        acceptance_config (Path): Complete saved service evidence fixture.
        tmp_path (Path): Isolated output directories.
        forbid_execution (dict[str, Mock]): Guards against model loading and network use.
    """
    builder = ServiceAcceptanceReport(acceptance_config)
    directory = builder.run(handoff=True, output_dir=tmp_path / "source").parent
    expected = tmp_path / "expected.zip"
    digest = pack_handoff(directory, expected)
    destination = tmp_path / "sender" / "actual.zip"

    service_acceptance_report.main([
        "--config", str(acceptance_config), "--run", "--handoff-zip", str(destination),
    ])

    assert destination.read_bytes() == expected.read_bytes()
    assert verify_handoff(destination, digest) == digest
    with ZipFile(destination) as archive:
        assert archive.read("report.json") == (directory / "report.json").read_bytes()
    assert list(destination.parent.iterdir()) == [destination]
    assert not builder.settings.output_dir.exists()
    for guard in forbid_execution.values():
        guard.assert_not_called()


def test_zip_refuses_existing_or_overlapping_targets(
    acceptance_config: Path, tmp_path: Path,
) -> None:
    """Guard existing archives and paths inside the selected replay sources.

    Args:
        acceptance_config (Path): Complete saved service evidence fixture.
        tmp_path (Path): Isolated output directory.
    """
    builder = ServiceAcceptanceReport(acceptance_config)
    existing = tmp_path / "existing.zip"
    existing.write_bytes(b"existing payload")
    with pytest.raises(FileExistsError):
        builder.run_zip(existing)
    assert existing.read_bytes() == b"existing payload"

    overlap = builder.replay.settings.output_dir / "handoff.zip"
    with pytest.raises(ValueError, match="overlaps"):
        builder.run_zip(overlap)
    assert not overlap.exists()


def test_pack_failure_leaves_no_archive_or_intermediate_report(
    acceptance_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clean private staging if ZIP publication fails after report verification.

    Args:
        acceptance_config (Path): Complete saved service evidence fixture.
        tmp_path (Path): Isolated output directory.
        monkeypatch (pytest.MonkeyPatch): Scoped packaging failure.
    """
    builder = ServiceAcceptanceReport(acceptance_config)
    output = tmp_path / "sender"
    failure = Mock(side_effect=OSError("test publication failure"))
    monkeypatch.setattr(service_acceptance_report, "pack_handoff", failure)
    with pytest.raises(OSError, match="test publication failure"):
        builder.run_zip(output / "handoff.zip")
    failure.assert_called_once()
    assert list(output.iterdir()) == []
