import argparse
import hashlib
import io
import json
import os
import re
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, BadZipFile, ZipFile, ZipInfo

_MANIFEST = "checksums.json"
_LIMITS = {"report.json": 1_048_576, "index.html": 2_097_152}
_FILE_LIMITS = {**_LIMITS, _MANIFEST: 4096}
_ARCHIVE_LIMIT = sum(_FILE_LIMITS.values()) + 65536


def _check_path(path: Path) -> None:
    """Reject symlinks in a selected handoff path.

    Args:
        path (Path): Selected directory or file before symlink resolution.
    """
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Handoff paths must not contain symlinks")


def _read_file(path: Path, limit: int) -> bytes:
    """Read one bounded regular handoff file.

    Args:
        path (Path): Fixed payload, manifest, or archive path.
        limit (int): Maximum accepted byte count.
    """
    _check_path(path)
    if not path.is_file():
        raise ValueError(f"Missing regular handoff file: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError(f"Handoff file is empty or exceeds its byte limit: {path.name}")
    return data


def _manifest(files: dict[str, bytes]) -> bytes:
    """Encode the canonical manifest for the two fixed payloads.

    Args:
        files (dict[str, bytes]): Bounded JSON and HTML snapshots.
    """
    manifest = {
        "schema_version": "1.0.0",
        "algorithm": "sha256",
        "files": {
            name: {
                "size_bytes": len(files[name]),
                "sha256": hashlib.sha256(files[name]).hexdigest(),
            }
            for name in _LIMITS
        },
    }
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _directory_files(directory: Path, limits: dict[str, int]) -> dict[str, bytes]:
    """Snapshot exactly the expected files from a handoff directory.

    Args:
        directory (Path): Selected handoff directory.
        limits (dict[str, int]): Required filenames and their byte limits.
    """
    _check_path(directory)
    if not directory.is_dir():
        raise ValueError("Handoff directory is missing")
    if {entry.name for entry in directory.iterdir()} != limits.keys():
        raise ValueError("Handoff directory contains missing or unexpected files")
    return {name: _read_file(directory / name, limit) for name, limit in limits.items()}


def _validate_zip_entry(entry: ZipInfo) -> None:
    """Check a ZIP entry's declared size and stored regular-file representation.

    Args:
        entry (ZipInfo): Entry metadata from the archive directory.
    """
    kind = stat.S_IFMT(entry.external_attr >> 16)
    if (entry.orig_filename != entry.filename or kind not in {0, stat.S_IFREG}
            or entry.is_dir() or entry.flag_bits & 1 or entry.compress_type != ZIP_STORED
            or not 0 < entry.file_size <= _FILE_LIMITS[entry.filename]
            or entry.compress_size != entry.file_size):
        raise ValueError("Handoff archive requires bounded, unencrypted, stored regular files")


def _archive_files(path: Path) -> dict[str, bytes]:
    """Read fixed entries from a bounded ZIP in memory.

    Args:
        path (Path): Received handoff ZIP file.
    """
    data = _read_file(path, _ARCHIVE_LIMIT)
    try:
        with ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if (len(entries) != len(_FILE_LIMITS)
                    or {entry.filename for entry in entries} != _FILE_LIMITS.keys()):
                raise ValueError("Handoff archive contains missing, duplicate, or unexpected files")
            for entry in entries:
                _validate_zip_entry(entry)
            return {entry.filename: archive.read(entry) for entry in entries}
    except (BadZipFile, EOFError, UnicodeError) as error:
        raise ValueError("Invalid handoff ZIP data") from error


def _verify_files(files: dict[str, bytes], expected_digest: str | None) -> str:
    """Verify canonical payload checksums and an optional independent manifest digest.

    Args:
        files (dict[str, bytes]): Received handoff manifest, JSON, and HTML snapshots.
        expected_digest (str | None): Expected manifest digest from the sender.
    """
    if expected_digest is not None and not re.fullmatch(r"[0-9a-f]{64}", expected_digest):
        raise ValueError("Expected manifest digest must be a lowercase SHA-256")
    supplied = files[_MANIFEST]
    digest = hashlib.sha256(supplied).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("Handoff manifest digest differs from the expected value")

    # Reconstruct the canonical bytes to keep manifest paths and metadata out of file lookup
    if supplied != _manifest(files):
        raise ValueError("Handoff checksums or file sizes differ from the supplied manifest")
    return digest


def write_manifest(staging: Path) -> None:
    """Add the manifest to a private stage containing the verified report files.

    Args:
        staging (Path): Fresh acceptance publication directory before atomic publication.
    """
    files = _directory_files(staging, _LIMITS)
    with (staging / _MANIFEST).open("xb") as stream:
        stream.write(_manifest(files))


def verify_handoff(directory: Path, expected_manifest_sha256: str | None = None) -> str:
    """Verify a directory or ZIP using only the Python standard library.

    Args:
        directory (Path): Received handoff directory or ZIP.
        expected_manifest_sha256 (str | None): Expected manifest digest from the sender.

    Returns:
        str: SHA-256 digest of the verified checksum manifest.
    """
    path = directory.absolute()
    _check_path(path)
    files = _directory_files(path, _FILE_LIMITS) if path.is_dir() else _archive_files(path)
    return _verify_files(files, expected_manifest_sha256)


def pack_handoff(
    directory: Path, destination: Path, expected_manifest_sha256: str | None = None,
) -> str:
    """Verify and publish a reproducible ZIP at a fresh path.

    Args:
        directory (Path): Produced handoff directory.
        destination (Path): New ZIP path outside the handoff directory.
        expected_manifest_sha256 (str | None): Expected manifest digest from the sender.
    """
    directory, destination = directory.absolute(), destination.absolute()
    _check_path(directory)
    _check_path(destination)
    if destination.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Write the archive outside its source handoff directory")
    if destination.exists():
        raise FileExistsError("Handoff archive already exists")
    files = _directory_files(directory, _FILE_LIMITS)
    digest = _verify_files(files, expected_manifest_sha256)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".handoff-", dir=destination.parent) as temp:
        staging = Path(temp) / "handoff.zip"
        with ZipFile(staging, "w", allowZip64=False) as archive:
            for name in sorted(files):
                entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = (stat.S_IFREG | 0o644) << 16
                archive.writestr(entry, files[name], compress_type=ZIP_STORED)
        verify_handoff(staging, digest)
        os.link(staging, destination)
    return digest


def main(argv: list[str] | None = None) -> None:
    """Verify a handoff or pack a verified directory as a ZIP.

    Args:
        argv (list[str] | None): CLI arguments, defaulting to process arguments.
    """
    parser = argparse.ArgumentParser(description="Verify or pack an offline acceptance handoff")
    parser.add_argument("path", type=Path)
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--pack", type=Path, metavar="DESTINATION")
    args = parser.parse_args(argv)
    try:
        if args.pack is None:
            digest = verify_handoff(args.path, args.expected_manifest_sha256)
        else:
            digest = pack_handoff(args.path, args.pack, args.expected_manifest_sha256)
    except (OSError, ValueError) as error:
        operation = "verification" if args.pack is None else "packaging"
        parser.exit(1, f"Handoff {operation} failed: {error}\n")
    print(f"Handoff verified. Manifest SHA-256 {digest}")


if __name__ == "__main__":
    main()
