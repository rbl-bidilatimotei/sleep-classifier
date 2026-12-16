import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from sleep_classifier.acceptance_html import ServiceAcceptanceHTML
from sleep_classifier.http_recovery_evidence import verify_recovery
from sleep_classifier.http_replay import HTTPReplayConfig

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/experiments"


@pytest.fixture
def archived_inputs(
    tmp_path: Path,
) -> tuple[Path, dict[str, Any], dict[str, Any], HTTPReplayConfig]:
    """Use tracked operator evidence without opening a service or restoring a checkpoint.

    Args:
        tmp_path (Path): Isolated copy of the recovery report and review.
    """
    for name in ("report.json", "verification.json"):
        shutil.copyfile(ARCHIVE / "cpu-recovery-operator-2026-12-16" / name, tmp_path / name)
    manifest = json.loads(
        (ARCHIVE / "cpu-bundle-validation-2026-12-07/bundle-manifest.json").read_bytes(),
    )
    replay_dir = ARCHIVE / "http-session-replay-2026-12-09"
    replay = json.loads((replay_dir / "report.json").read_bytes())
    settings = replace(HTTPReplayConfig.load(ROOT / "configs/http-session-replay.yaml"),
                       output_dir=replay_dir)
    return tmp_path / "report.json", manifest, replay, settings


def test_recovery_keeps_its_own_bundle_and_runtime(
    archived_inputs: tuple[Path, dict[str, Any], dict[str, Any], HTTPReplayConfig],
) -> None:
    """Verify the archived cross-runtime replay binding and expose the difference in HTML.

    Args:
        archived_inputs (tuple[Path, dict[str, Any], dict[str, Any], HTTPReplayConfig]):
            Archived inputs and replay settings.
    """
    _, manifest, _, _ = archived_inputs
    result = verify_recovery(*archived_inputs)
    assert result["runtime"]["source_revision"] != manifest["runtime"]["source_revision"]
    assert result["bundle_id"] != manifest["bundle_id"]
    assert result["records_match_verified_replay_after_bundle_id"]
    assert result["control"]["event_requests"] == 76 and result["fault"]["event_requests"] == 77
    html = ServiceAcceptanceHTML({"response_loss_recovery": result})._recovery()
    assert result["runtime"]["source_revision"] in html
    assert "Accepted reply loss" in html and "Duplicate records" in html


@pytest.mark.parametrize(("field", "message"), [
    ("review", "does not bind"),
    ("retry", "counts differ"),
    ("state", "model state differs"),
    ("checkpoint", "package differs"),
    ("revision", "package differs"),
    ("records", "output digest differs"),
    ("events", "inputs differ"),
])
def test_recovery_rejects_mismatched_archived_evidence(
    archived_inputs: tuple[Path, dict[str, Any], dict[str, Any], HTTPReplayConfig],
    field: str, message: str,
) -> None:
    """Reject changed claims even when the companion digest matches their bytes.

    Args:
        archived_inputs (tuple[Path, dict[str, Any], dict[str, Any], HTTPReplayConfig]):
            Archived inputs and replay settings.
        field (str): Claim to change in an otherwise valid archive.
        message (str): Expected verification failure.
    """
    path, _, _, _ = archived_inputs
    report = json.loads(path.read_bytes())
    if field == "retry":
        report["fault"]["retries"] = True
    elif field == "state":
        report["server_reported_integrity"]["state_sha256"] = "0" * 64
    elif field == "checkpoint":
        report["package_preflight"]["checkpoint_sha256"] = "0" * 64
    elif field == "revision":
        report["package_preflight"]["wheel"]["source_revision"] = "b" * 40
    elif field == "records":
        report["records_sha256"] = "0" * 64
    elif field == "events":
        report["inputs_sha256"] = "0" * 64
    path.write_text(json.dumps(report))
    review_path = path.with_name("verification.json")
    if field != "review":
        review = json.loads(review_path.read_bytes())
        review["report_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        review_path.write_text(json.dumps(review))
    with pytest.raises(ValueError, match=message):
        verify_recovery(*archived_inputs)
