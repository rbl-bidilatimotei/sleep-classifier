import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx2 as httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from IPython.core.inputtransformer2 import TransformerManager
from test_bundle_loader import bundle_dir as bundle_dir
from test_bundle_loader import checkpoint as checkpoint
from test_cpu_bundle_contract import cpu_bundle_dir as cpu_bundle_dir
from test_http_evidence_notebook import RecordingShell
from test_http_replay_integration import ApplicationTransport

from sleep_classifier.bundle_runtime import RuntimeIdentity
from sleep_classifier.http_lifecycle_audit import HTTPServiceLifecycleAudit
from sleep_classifier.http_service import create_app
from sleep_classifier.service_config import ServiceConfig
from sleep_classifier.service_sessions import SessionService

ROOT = Path(__file__).resolve().parents[1]


def audit_config(tmp_path: Path, bundle: Path | None = None) -> Path:
    """Create alternate operator settings without starting a service.

    Args:
        tmp_path (Path): Isolated directory for settings and prospective evidence.
        bundle (Path | None): Optional random-weight CPU fixture path.
    """
    settings = {
        "base_url": "http://testserver", "bundle_dir": str(bundle or tmp_path / "bundle"),
        "output_dir": str(tmp_path / "audit-output"), "request_timeout_seconds": 10,
        "max_response_bytes": 262144, "session_id": "synthetic-lifecycle",
    }
    config = tmp_path / "alternate-audit.yaml"
    config.write_text(yaml.safe_dump(settings))
    return config


def execute_audit_cell(config: Path, enabled: bool) -> RecordingShell:
    """Run the actual notebook gate with a recording shell and alternate settings.

    Args:
        config (Path): Selected synthetic audit configuration.
        enabled (bool): Explicit live-audit gate.
    """
    import logging

    notebook = json.loads((ROOT / "notebooks/52_http_lifecycle_audit.ipynb").read_text())
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if cell["cell_type"] == "code" and "elif RUN_AUDIT:" in "".join(cell["source"]))
    shell = RecordingShell()
    environment: dict[str, Any] = {
        "RUN_AUDIT": enabled, "experiment": HTTPServiceLifecycleAudit(config),
        "logger": logging.getLogger("audit_notebook_test"), "ROOT": ROOT, "get_ipython": shell,
    }
    shell.namespace = environment
    transformed = TransformerManager().transform_cell(source)
    exec(compile(transformed, "notebook52_audit", "exec"), environment)
    return shell


def test_audit_cell_uses_active_config_without_running_a_process(tmp_path: Path) -> None:
    """Generate the enabled CLI command from a nondefault experiment config.

    Args:
        tmp_path (Path): Isolated configuration and output parent.
    """
    config = audit_config(tmp_path)
    shell = execute_audit_cell(config, enabled=True)
    assert len(shell.commands) == 1 and str(config) in shell.commands[0]
    assert "--run" in shell.commands[0]
    assert "configs/http-lifecycle-audit.yaml" not in shell.commands[0]
    assert not (tmp_path / "audit-output").exists()


def test_disabled_audit_cell_submits_nothing(tmp_path: Path) -> None:
    """Keep default notebook inspection free of shell or HTTP execution.

    Args:
        tmp_path (Path): Isolated configuration and output parent.
    """
    shell = execute_audit_cell(audit_config(tmp_path), enabled=False)
    assert shell.commands == [] and shell.magics == []


def test_existing_output_prevents_notebook_resubmission(tmp_path: Path) -> None:
    """Preserve even incomplete audit evidence without trying another live run.

    Args:
        tmp_path (Path): Isolated configuration and output parent.
    """
    config = audit_config(tmp_path)
    (tmp_path / "audit-output").mkdir()
    shell = execute_audit_cell(config, enabled=True)
    assert shell.commands == [] and shell.magics == []
    assert list((tmp_path / "audit-output").iterdir()) == []


def test_notebook_defaults_are_explained_and_output_free() -> None:
    """Skip every setup, live-audit, and export command during HTML generation."""
    notebook = json.loads((ROOT / "notebooks/52_http_lifecycle_audit.ipynb").read_text())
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
    source = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
    assert "RUN_SETUP = False" in source and "RUN_AUDIT = False" in source
    assert "inspect_bundle(" in source and "EvaluationBundle(" not in source
    assert "experiment.config_path" in source


def test_audit_passes_actual_cpu_routes_without_prediction_epochs(
    tmp_path: Path, cpu_bundle_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check real API ownership and cancellation with a random-weight CPU bundle.

    Args:
        tmp_path (Path): Isolated audit configuration and evidence output.
        cpu_bundle_dir (Path): Complete version-1.1 random-weight CPU fixture.
        monkeypatch (pytest.MonkeyPatch): Guards for observer restoration and GPU use.
    """
    import torch

    service = SessionService(ServiceConfig(bundle_dir=cpu_bundle_dir))
    with TestClient(create_app(service=service)) as client:
        assert client.get("/readyz").status_code == 200
        monkeypatch.setattr(torch, "load", Mock(side_effect=AssertionError("No observer restore")))
        monkeypatch.setattr(RuntimeIdentity, "verify",
                            Mock(side_effect=AssertionError("No observer runtime validation")))
        monkeypatch.setattr(torch.backends.mps, "is_available",
                            Mock(side_effect=AssertionError("No MPS query")))
        monkeypatch.setattr(torch.cuda, "is_available",
                            Mock(side_effect=AssertionError("No CUDA query")))
        transport = httpx.MockTransport(ApplicationTransport(client))
        experiment = HTTPServiceLifecycleAudit(audit_config(tmp_path, cpu_bundle_dir))
        report_path = experiment.run(transport)
        assert service._session is None
    report = json.loads(report_path.read_text())
    assert report["status"] == "passed" and report["request_count"] == 12
    assert report["completed_cases"] == 11 and all(case["passed"] for case in report["cases"])
    assert report["planned_owner_cancellation_passed"] is True
    assert report["automatic_cleanup_requests"] == report["automatic_retries"] == 0
    assert report["sensor_events_submitted"] == report["prediction_epochs_requested"] == 0
    assert report["server_reported_integrity"]["weights_unchanged"] is True
    assert "session_token" not in report_path.read_text()
