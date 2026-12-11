import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from test_http_idle_expiry_audit import idle_config as idle_config
from test_http_idle_notebook import execute_audit_cell

from sleep_classifier import http_idle_expiry_audit
from sleep_classifier.http_idle_expiry_audit import HTTPIdleExpiryAudit
from sleep_classifier.idle_response_window import IdleResponseWindowEvidence

ROOT = Path(__file__).resolve().parents[1]
NAME = "55_http_idle_response_window.ipynb"


def test_fresh_followup_uses_selected_config(idle_config: Path) -> None:
    """Record the actual enabled notebook command without submitting any HTTP requests.

    Args:
        idle_config (Path): Alternate synthetic configuration and fresh output location.
    """
    shell = execute_audit_cell(idle_config, enabled=True, notebook_name=NAME)
    assert len(shell.commands) == 1 and str(idle_config) in shell.commands[0]
    assert "--run" in shell.commands[0]
    assert not HTTPIdleExpiryAudit(idle_config).settings.output_dir.exists()


def test_disabled_followup_submits_nothing(idle_config: Path) -> None:
    """Keep default report inspection free of live requests and waits.

    Args:
        idle_config (Path): Alternate synthetic configuration and fresh output location.
    """
    shell = execute_audit_cell(idle_config, enabled=False, notebook_name=NAME)
    assert shell.commands == [] and shell.magics == []


def test_existing_followup_preserves_evidence(idle_config: Path) -> None:
    """Prevent automatic repeat execution even for an incomplete existing destination.

    Args:
        idle_config (Path): Alternate synthetic configuration and fresh output location.
    """
    HTTPIdleExpiryAudit(idle_config).settings.output_dir.mkdir(parents=True)
    shell = execute_audit_cell(idle_config, enabled=True, notebook_name=NAME)
    assert shell.commands == [] and shell.magics == []


def test_stale_kernel_is_rejected_before_an_experiment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the actual import cell when a cached observer exposes an old schema.

    Args:
        monkeypatch (pytest.MonkeyPatch): Isolated module, path, and directory replacements.
    """
    notebook = json.loads((ROOT / "notebooks" / NAME).read_text())
    source = next("".join(c["source"]) for c in notebook["cells"]
                  if c["cell_type"] == "code" and "REPORT_SCHEMA_VERSION" in "".join(c["source"]))
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    monkeypatch.setattr(http_idle_expiry_audit, "REPORT_SCHEMA_VERSION", "1.0.0")
    with pytest.raises(RuntimeError, match="Restart the kernel"):
        exec(compile(source, "notebook55_imports", "exec"), {})


def test_cached_legacy_report_cannot_be_upgraded(idle_config: Path) -> None:
    """Reject an old report before interpreting its readiness-only timing flag.

    Args:
        idle_config (Path): Synthetic source hashes and isolated output location.
    """
    import logging

    experiment = HTTPIdleExpiryAudit(idle_config)
    report = {
        "schema_version": "1.0.0", "status": "passed",
        "expected_manifest_sha256": hashlib.sha256(
            (experiment.settings.bundle_dir / "manifest.json").read_bytes(),
        ).hexdigest(),
        "service_config_sha256": hashlib.sha256(
            experiment.settings.service_config.read_bytes(),
        ).hexdigest(),
    }
    output = experiment.settings.output_dir
    output.mkdir(parents=True)
    path = output / "report.json"
    path.write_text(json.dumps(report))
    original = path.read_bytes()
    notebook = json.loads((ROOT / "notebooks" / NAME).read_text())
    source = next("".join(c["source"]) for c in notebook["cells"]
                  if c["cell_type"] == "code" and "report_path =" in "".join(c["source"]))
    displayed: list[Any] = []
    environment: dict[str, Any] = {
        "experiment": experiment, "expected_manifest": {"expected": True},
        "hashlib": hashlib, "json": json, "display": displayed.append,
        "logger": logging.getLogger("legacy_test"),
        "IdleResponseWindowEvidence": IdleResponseWindowEvidence,
    }
    with pytest.raises(ValueError, match="Legacy evidence"):
        exec(compile(source, "notebook55_cached_evidence", "exec"), environment)
    assert path.read_bytes() == original and displayed == []


def test_followup_notebook_explains_safe_defaults() -> None:
    """Keep setup and live requests explicitly gated and every code cell explained."""
    notebook = json.loads((ROOT / "notebooks" / NAME).read_text())
    cells = notebook["cells"]
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == [] and cell["execution_count"] is None
        assert cells[index - 1]["cell_type"] == "markdown"
        explanation = "".join(cells[index - 1]["source"])
        assert "**What:**" in explanation and "**Why:**" in explanation
        source = "".join(cell["source"])
        if any(line.lstrip().startswith(("!", "%cd")) for line in source.splitlines()):
            assert "skip-execution" in cell["metadata"]["tags"]
    source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert "RUN_SETUP = False" in source and "RUN_AUDIT = False" in source
    assert "IdleResponseWindowEvidence.verify(report)" in source
    assert 'report["schema_version"] != "1.1.0"' in source
    assert "EvaluationBundle(" not in source
