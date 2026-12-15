import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from check_wheel import WheelPackageCheck

from sleep_classifier.bundle_loader import inspect_bundle

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs/experiments/cpu-bundle-validation-2026-12-07/bundle-manifest.json"
BUNDLE_ID = "motion-seed42-fold01-cpu-recovery-v1.1"
_REQUIRED_MODULES = {
    "sleep_classifier/recovering_session_client.py",
    "sleep_classifier/server_receipts.py",
}


def check_package(bundle: Path, wheel: Path, revision: str) -> dict[str, Any]:
    """Check the selected CPU bundle and wheel without restoring a checkpoint.

    Args:
        bundle (Path): Fresh CPU recovery export directory.
        wheel (Path): Runtime wheel built at the selected source revision.
        revision (str): Full Git commit hash selected for the audit.
    """
    candidate = inspect_bundle(bundle)
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    _check_bundle(candidate, reference, revision)
    lock_digest = hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest()
    if candidate["files"]["environment_lock"]["sha256"] != lock_digest:
        raise ValueError("Bundle lock differs from the selected build context")
    package = WheelPackageCheck(wheel, revision, ROOT / "pyproject.toml").run()
    with ZipFile(wheel) as archive:
        if not _REQUIRED_MODULES.issubset(archive.namelist()):
            raise ValueError("Wheel lacks the recovery client or server receipt module")
    with wheel.open("rb") as stream:
        wheel_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "status": "passed",
        "scope": "offline_package_preflight",
        "bundle_id": candidate["bundle_id"],
        "checkpoint_sha256": candidate["files"]["checkpoint"]["sha256"],
        "source_checkpoint_sha256": candidate["provenance"]["source_checkpoint_sha256"],
        "environment_lock_sha256": lock_digest,
        "wheel_sha256": wheel_digest,
        "wheel": package,
    }


def _check_bundle(
    candidate: dict[str, Any], reference: dict[str, Any], revision: str,
) -> None:
    """Require the registered frozen development source and matching runtime selection.

    Args:
        candidate (dict[str, Any]): File-verified recovery CPU bundle manifest.
        reference (dict[str, Any]): Archived manifest for the established CPU export.
        revision (str): Full commit selected for both the bundle and wheel.
    """
    runtime = candidate["runtime"]
    if (candidate["schema_version"] != "1.1.0" or runtime["validated_device"] != "cpu"
            or candidate["bundle_id"] != BUNDLE_ID):
        raise ValueError("Select the dedicated CPU recovery bundle")
    if runtime["source_revision"] != revision:
        raise ValueError("Bundle runtime revision differs from the selected wheel revision")
    if any(candidate[key] != reference[key] for key in ("model", "provenance")):
        raise ValueError("Bundle model or frozen development provenance differs from the reference")
    candidate_cpu, reference_cpu = candidate["backend_validation"], reference["backend_validation"]
    fields = ("source_predictions_sha256", "reference_rows_sha256", "validation_epochs")
    if any(candidate_cpu[key] != reference_cpu[key] for key in fields):
        raise ValueError("Bundle CPU validation uses different development evidence")


def main() -> None:
    """Print the metadata-only package result for one selected revision."""
    parser = argparse.ArgumentParser(description="Check a frozen CPU recovery bundle and wheel")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--expected-revision", required=True)
    args = parser.parse_args()
    print(json.dumps(check_package(args.bundle, args.wheel, args.expected_revision), indent=2))


if __name__ == "__main__":
    main()
