import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_http_replay_evidence import evidence_config as evidence_config
from test_service_acceptance_report import acceptance_config as acceptance_config
from test_service_acceptance_report import forbid_execution as forbid_execution

from sleep_classifier.acceptance_handoff import verify_handoff, write_manifest
from sleep_classifier.service_acceptance_report import ServiceAcceptanceReport

ROOT = Path(__file__).resolve().parents[1]


def test_export_preserves_report_bytes_and_seals_both_files(
    acceptance_config: Path, tmp_path: Path, forbid_execution: dict[str, Mock],
) -> None:
    """Compare handoff contents with an ordinary publication of the same evidence.

    Args:
        acceptance_config (Path): Complete saved synthetic service evidence.
        tmp_path (Path): Isolated output directories.
        forbid_execution (dict[str, Mock]): Guards against model loading and network use.
    """
    builder = ServiceAcceptanceReport(acceptance_config)
    original = builder.run().parent
    destination = tmp_path / "handoff"
    assert builder.run(handoff=True, output_dir=destination) == destination / "report.json"
    assert {path.name for path in destination.iterdir()} == {
        "report.json", "index.html", "checksums.json",
    }
    for name in ("report.json", "index.html"):
        assert (original / name).read_bytes() == (destination / name).read_bytes()
    assert verify_handoff(destination) == hashlib.sha256(
        (destination / "checksums.json").read_bytes(),
    ).hexdigest()
    with pytest.raises(FileExistsError):
        builder.run(handoff=True, output_dir=destination)
    for guard in forbid_execution.values():
        guard.assert_not_called()


@pytest.fixture
def package(tmp_path: Path) -> Path:
    """Create a small sealed fixture independent of service dependencies.

    Args:
        tmp_path (Path): Temporary location for the two representative payloads.
    """
    directory = tmp_path / "handoff"
    directory.mkdir()
    (directory / "report.json").write_text('{"status":"passed"}\n', encoding="utf-8")
    (directory / "index.html").write_text("<h1>Saved evidence</h1>\n", encoding="utf-8")
    write_manifest(directory)
    return directory


@pytest.mark.parametrize("change", ["html", "json", "manifest", "extra", "missing", "link", "wide"])
def test_verify_rejects_malformed_or_changed_package(package: Path, change: str) -> None:
    """Reject payload changes, invalid manifests, extra files, and linked or oversized files.

    Args:
        package (Path): Valid sealed package in a temporary directory.
        change (str): Mutation applied by the test.
    """
    if change == "html":
        (package / "index.html").write_text("different HTML", encoding="utf-8")
    elif change == "json":
        (package / "report.json").write_text("{}", encoding="utf-8")
    elif change == "manifest":
        path = package / "checksums.json"
        manifest = json.loads(path.read_bytes())
        manifest["files"]["../../other"] = manifest["files"].pop("report.json")
        path.write_text(json.dumps(manifest), encoding="utf-8")
    elif change == "extra":
        (package / "unexpected.json").touch()
    elif change == "missing":
        (package / "index.html").unlink()
    elif change == "wide":
        with (package / "index.html").open("wb") as stream:
            stream.truncate(2_097_153)
    else:
        external = package.parent / "index.html"
        (package / "index.html").rename(external)
        (package / "index.html").symlink_to(external)
    with pytest.raises(ValueError):
        verify_handoff(package)


def test_sender_digest_detects_resealed_package(package: Path) -> None:
    """Use a separately supplied digest to detect replacement of payload and manifest together.

    Args:
        package (Path): Originally verified handoff.
    """
    original_digest = verify_handoff(package)
    (package / "index.html").write_text("Different page", encoding="utf-8")
    (package / "checksums.json").unlink()
    write_manifest(package)
    assert verify_handoff(package) != original_digest
    with pytest.raises(ValueError, match="expected value"):
        verify_handoff(package, original_digest)


def test_receiver_cli_works_without_site_packages(package: Path, tmp_path: Path) -> None:
    """Run the receiver from source in isolation with only the package and verifier module.

    Args:
        package (Path): Sealed test handoff outside the receiver checkout.
        tmp_path (Path): Temporary dependency-free receiver checkout.
    """
    checkout = tmp_path / "receiver"
    source = checkout / "src/sleep_classifier"
    source.mkdir(parents=True)
    for name in ("__init__.py", "acceptance_handoff.py"):
        shutil.copyfile(ROOT / "src/sleep_classifier" / name, source / name)

    env = {**os.environ, "PYTHONPATH": str(checkout / "src")}
    command = [sys.executable, "-S", "-m", "sleep_classifier.acceptance_handoff", str(package)]
    result = subprocess.run(command, cwd=checkout, env=env, capture_output=True, check=True)
    assert verify_handoff(package).encode() in result.stdout
    (package / "index.html").write_text("changed", encoding="utf-8")
    rejected = subprocess.run(command, cwd=checkout, env=env, capture_output=True, check=False)
    assert rejected.returncode == 1 and b"verification failed" in rejected.stderr
