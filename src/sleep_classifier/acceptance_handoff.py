import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

_MANIFEST = "checksums.json"
_LIMITS = {"report.json": 1_048_576, "index.html": 2_097_152}
_MANIFEST_LIMIT = 4096


def _check_path(path: Path) -> None:
    """Reject symlinks in a selected handoff path.

    Args:
        path (Path): Selected directory or file before symlink resolution.
    """
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Handoff paths must not contain symlinks")


def _checksum(path: Path, limit: int) -> dict[str, int | str]:
    """Hash a bounded regular file and record its actual byte count.

    Args:
        path (Path): Fixed JSON or HTML payload path.
        limit (int): Maximum accepted byte count.
    """
    _check_path(path)
    if not path.is_file():
        raise ValueError(f"Missing regular handoff file: {path.name}")
    digest = hashlib.sha256()
    count = 0

    with path.open("rb") as stream:
        while chunk := stream.read(min(65536, limit - count + 1)):
            count += len(chunk)
            if count > limit:
                raise ValueError(f"Handoff file exceeds its byte limit: {path.name}")
            digest.update(chunk)

    if count == 0:
        raise ValueError(f"Handoff file is empty: {path.name}")
    return {"size_bytes": count, "sha256": digest.hexdigest()}


def _manifest(directory: Path) -> dict[str, Any]:
    """Describe exactly the two published payloads.

    Args:
        directory (Path): Directory containing the handoff JSON and HTML.
    """
    return {
        "schema_version": "1.0.0",
        "algorithm": "sha256",
        "files": {name: _checksum(directory / name, limit) for name, limit in _LIMITS.items()},
    }


def _encode(manifest: dict[str, Any]) -> bytes:
    """Produce canonical manifest bytes with no timestamps or machine-specific paths.

    Args:
        manifest (dict[str, Any]): Checksum and length records for the two fixed files.
    """
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_manifest(staging: Path) -> None:
    """Add the manifest to a private stage containing the verified report files.

    Args:
        staging (Path): Fresh acceptance publication directory before atomic publication.
    """
    _check_path(staging)
    if {entry.name for entry in staging.iterdir()} != set(_LIMITS):
        raise ValueError("Handoff staging requires exactly the acceptance JSON and HTML")
    with (staging / _MANIFEST).open("xb") as stream:
        stream.write(_encode(_manifest(staging)))


def verify_handoff(directory: Path, expected_manifest_sha256: str | None = None) -> str:
    """Verify a handoff's exact files using only the Python standard library.

    Args:
        directory (Path): Received handoff directory.
        expected_manifest_sha256 (str | None): Expected manifest digest from the sender.

    Returns:
        str: SHA-256 digest of the verified checksum manifest.
    """
    directory = directory.absolute()
    _check_path(directory)
    if not directory.is_dir():
        raise ValueError("Handoff directory is missing")
    if expected_manifest_sha256 is not None and not re.fullmatch(
        r"[0-9a-f]{64}", expected_manifest_sha256,
    ):
        raise ValueError("Expected manifest digest must be a lowercase SHA-256")

    expected_names = {*_LIMITS, _MANIFEST}
    if {entry.name for entry in directory.iterdir()} != expected_names:
        raise ValueError("Handoff must contain only report.json, index.html, and checksums.json")
    path = directory / _MANIFEST
    _check_path(path)
    if not path.is_file():
        raise ValueError("Handoff manifest must be a regular file")
    with path.open("rb") as stream:
        supplied = stream.read(_MANIFEST_LIMIT + 1)
    if len(supplied) > _MANIFEST_LIMIT:
        raise ValueError("Handoff manifest exceeds its byte limit")
    digest = hashlib.sha256(supplied).hexdigest()
    if expected_manifest_sha256 is not None and digest != expected_manifest_sha256:
        raise ValueError("Handoff manifest digest differs from the expected value")

    # Reconstruct the canonical bytes to keep manifest paths and metadata out of file lookup
    if supplied != _encode(_manifest(directory)):
        raise ValueError("Handoff checksums or file sizes differ from the supplied manifest")
    return digest


def main(argv: list[str] | None = None) -> None:
    """Verify a received package and print its checksum manifest digest.

    Args:
        argv (list[str] | None): CLI arguments, defaulting to process arguments.
    """
    parser = argparse.ArgumentParser(description="Verify an offline acceptance handoff")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expected-manifest-sha256")
    args = parser.parse_args(argv)
    try:
        digest = verify_handoff(args.directory, args.expected_manifest_sha256)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Handoff verification failed: {error}\n")
    print(f"Handoff verified. Manifest SHA-256 {digest}")


if __name__ == "__main__":
    main()
