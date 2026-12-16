import argparse
import json
import logging
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx2 as httpx
from check_recovery_package import ROOT, check_package

from sleep_classifier.bundle_loader import inspect_bundle
from sleep_classifier.bundle_publication import publish_directory
from sleep_classifier.bundle_runtime import RuntimeIdentity
from sleep_classifier.cpu_recovery_audit import EVENT_COUNT, CPURecoveryAudit
from sleep_classifier.http_replay_validation import load_replay_events


def run(bundle: Path, wheel: Path, run_id: str, port: int) -> Path:
    """Publish successful recovery evidence to a fresh local run directory.

    Args:
        bundle (Path): Dedicated frozen CPU recovery bundle.
        wheel (Path): Exact wheel used to build the running service.
        run_id (str): Fresh output name under artifacts/cpu-recovery-audit.
        port (int): IPv4 loopback port of the matching CPU service.
    """
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", run_id) is None:
        raise ValueError("Invalid audit run identifier")
    parent = ROOT / "artifacts/cpu-recovery-audit"
    output = parent / run_id
    if output.exists() or any(path.is_symlink() for path in (output, parent, parent.parent)):
        raise FileExistsError("Select a fresh audit run identifier and unlinked output path")
    revision = RuntimeIdentity.from_checkout(ROOT)["source_revision"]
    package = check_package(bundle, wheel, revision)
    manifest = inspect_bundle(bundle)
    if (manifest["runtime"]["source_revision"] != revision
            or manifest["files"]["checkpoint"]["sha256"] != package["checkpoint_sha256"]):
        raise ValueError("Bundle changed after packaging preflight")
    events = load_replay_events(ROOT / "examples/raw-session/session.jsonl", EVENT_COUNT, 4096)
    audit = CPURecoveryAudit(port, manifest, events)

    # The observer forwards the original request directly, without redirect or connection retry
    with httpx.HTTPTransport(retries=0, trust_env=False) as transport:
        report = audit.run(transport.handle_request)
    if check_package(bundle, wheel, revision) != package or inspect_bundle(bundle) != manifest:
        raise ValueError("Bundle or wheel changed during the audit")
    report.update(package_preflight=package, expected_runtime=manifest["runtime"])

    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".recovery-", dir=parent) as directory:
        staged = Path(directory)
        (staged / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        publish_directory(staged, output)
    return output / "report.json"


def main() -> None:
    """Run the explicitly selected loopback audit."""
    parser = argparse.ArgumentParser(description="Audit frozen CPU response-loss recovery")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--run", action="store_true", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    result = run(args.bundle, args.wheel, args.run_id, args.port)
    logging.getLogger(__name__).info("Saved recovery evidence: %s", result)


if __name__ == "__main__":
    main()
