import os
import stat
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest
from test_acceptance_handoff import package as package

from sleep_classifier.acceptance_handoff import pack_handoff, verify_handoff

ROOT = Path(__file__).resolve().parents[1]


def test_zip_reproducibility_and_clean_python_verification(package: Path, tmp_path: Path) -> None:
    """Pack identical bytes twice and verify from a receiver without site packages.

    Args:
        package (Path): Complete sealed handoff directory.
        tmp_path (Path): Isolated archive and receiver paths.
    """
    digest = verify_handoff(package)
    first, second = tmp_path / "first.zip", tmp_path / "second.zip"
    assert pack_handoff(package, first, digest) == digest
    os.chmod(package / "index.html", 0o600)
    os.utime(package / "report.json", (1_234_567_890, 1_234_567_890))
    pack_handoff(package, second)
    assert first.read_bytes() == second.read_bytes()
    with ZipFile(first) as archive:
        assert archive.namelist() == ["checksums.json", "index.html", "report.json"]
        for name in archive.namelist():
            assert archive.read(name) == (package / name).read_bytes()

    result = subprocess.run(
        [sys.executable, "-S", "-m", "sleep_classifier.acceptance_handoff", str(first),
         "--expected-manifest-sha256", digest],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True, check=True,
    )
    assert digest.encode() in result.stdout


def test_pack_rejects_existing_output_and_invalid_source(package: Path, tmp_path: Path) -> None:
    """Preserve existing paths and publish only a verified handoff snapshot.

    Args:
        package (Path): Complete sealed handoff directory.
        tmp_path (Path): Isolated archive paths.
    """
    target = tmp_path / "handoff.zip"
    pack_handoff(package, target)
    original = target.read_bytes()
    with pytest.raises(FileExistsError):
        pack_handoff(package, target)
    with pytest.raises(ValueError, match="outside"):
        pack_handoff(package, package / "inside.zip")
    (package / "index.html").write_text("different HTML", encoding="utf-8")
    with pytest.raises(ValueError, match="checksums"):
        pack_handoff(package, tmp_path / "invalid.zip")
    assert target.read_bytes() == original
    assert not (tmp_path / "invalid.zip").exists()


@pytest.mark.parametrize("change", ["html", "extra", "duplicate", "link", "compressed", "oversize"])
def test_verify_rejects_changed_archive(package: Path, tmp_path: Path, change: str) -> None:
    """Reject modified payloads and archives outside the fixed regular-file ZIP format.

    Args:
        package (Path): Complete sealed handoff directory.
        tmp_path (Path): Isolated output path.
        change (str): Altered archive payload or entry metadata.
    """
    target = tmp_path / "altered.zip"
    with ZipFile(target, "w") as archive:
        for name in ("checksums.json", "index.html", "report.json"):
            data = (package / name).read_bytes()
            if name == "index.html" and change == "html":
                data += b"modified"
            if name == "index.html" and change == "link":
                entry = ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(entry, data)
            elif name == "index.html" and change == "oversize":
                archive.writestr(name, b"x" * 2_097_153)
            else:
                archive.writestr(name, data, compress_type=ZIP_DEFLATED if change == "compressed"
                                 else None)
        if change == "extra":
            archive.writestr("extra.txt", b"extra")
        if change == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate name"):
                archive.writestr("report.json", b"{}")
    with pytest.raises(ValueError):
        verify_handoff(target)


def test_archive_will_not_reinterpret_an_invalid_zip(tmp_path: Path) -> None:
    """Report a stable verification failure for incomplete archive bytes.

    Args:
        tmp_path (Path): Isolated invalid archive path.
    """
    target = tmp_path / "invalid.zip"
    target.write_bytes(b"PK\x03\x04")
    with pytest.raises(ValueError, match="Invalid handoff ZIP"):
        verify_handoff(target)
