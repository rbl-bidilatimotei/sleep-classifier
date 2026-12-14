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
from sleep_classifier.http_idle_expiry_audit import HTTPIdleExpiryAudit
from sleep_classifier.http_service import create_app
from sleep_classifier.http_transport import HTTPReplayError
from sleep_classifier.service_config import ServiceConfig
from sleep_classifier.service_sessions import ServiceError, SessionService

ROOT = Path(__file__).resolve().parents[1]


class VirtualTime:
    """Share deterministic elapsed time between the observer and in-process service."""

    def __init__(self) -> None:
        """Start at zero without sleeping or reading the host clock."""
        self.value = 0.0
        self.delays: list[float] = []


    def __call__(self) -> float:
        """Return the current synthetic monotonic time."""
        return self.value


    def sleep(self, duration: float) -> None:
        """Advance simulated time without blocking the test process.

        Args:
            duration (float): Requested bounded wait.
        """
        self.delays.append(duration)
        self.value += duration


class RefreshingRejectedService(SessionService):
    """Inject a TTL-refresh bug to prove the audit rejects that behavior."""

    def submit(self, event: dict[str, Any], token: str | None, sequence: int) -> dict[str, Any]:
        """Incorrectly refresh activity after a rejected request for the negative control.

        Args:
            event (dict[str, Any]): Synthetic versioned request body.
            token (str | None): Claimed ownership token.
            sequence (int): Requested event sequence.
        """
        try:
            return super().submit(event, token, sequence)
        except ServiceError:
            if self._session is not None:
                self._session.last_activity = self._clock()
            raise


def audit_config(tmp_path: Path, bundle: Path | None = None) -> Path:
    """Select an isolated client output and dedicated short-timeout service file.

    Args:
        tmp_path (Path): Temporary configuration and evidence parent.
        bundle (Path | None): Optional random-weight CPU fixture path.
    """
    location = bundle or tmp_path / "bundle"
    profile = {"bundle_dir": str(location), "max_buffered_events": 8192,
               "max_epochs_per_event": 128, "max_line_bytes": 4096,
               "max_session_events": 2000000, "idle_timeout_seconds": 3}
    (tmp_path / "service.yaml").write_text(yaml.safe_dump(profile))
    settings = {"base_url": "http://testserver", "bundle_dir": str(location),
                "service_config": "service.yaml", "output_dir": "audit-output",
                "request_timeout_seconds": 2, "max_response_bytes": 262144,
                "session_id": "synthetic-idle"}
    config = tmp_path / "alternate-idle.yaml"
    config.write_text(yaml.safe_dump(settings))
    return config


def execute_audit_cell(
    config: Path, enabled: bool, notebook_name: str = "54_http_idle_expiry_audit.ipynb",
) -> RecordingShell:
    """Execute notebook 54's actual gate with an inert recording shell.

    Args:
        config (Path): Alternate client and service configuration.
        enabled (bool): Explicit live-audit gate.
        notebook_name (str): Source notebook containing the shared audit operation pattern.
    """
    import logging

    notebook = json.loads((ROOT / "notebooks" / notebook_name).read_text())
    source = next("".join(c["source"]) for c in notebook["cells"]
                  if c["cell_type"] == "code" and "elif RUN_AUDIT:" in "".join(c["source"]))
    shell = RecordingShell()
    environment: dict[str, Any] = {
        "RUN_AUDIT": enabled, "experiment": HTTPIdleExpiryAudit(config),
        "logger": logging.getLogger("idle_notebook_test"), "get_ipython": shell, "ROOT": ROOT,
    }
    shell.namespace = environment
    transformed = TransformerManager().transform_cell(source)
    exec(compile(transformed, "notebook54_audit", "exec"), environment)
    return shell


def test_fresh_notebook_uses_active_config(tmp_path: Path) -> None:
    """Generate the enabled CLI command from a nondefault config without executing it.

    Args:
        tmp_path (Path): Isolated configuration parent.
    """
    config = audit_config(tmp_path)
    shell = execute_audit_cell(config, enabled=True)
    assert len(shell.commands) == 1 and str(config) in shell.commands[0]
    assert "--run" in shell.commands[0]
    assert not (tmp_path / "audit-output").exists()


def test_disabled_notebook_has_no_shell_operations(tmp_path: Path) -> None:
    """Keep normal notebook inspection free of live requests and waits.

    Args:
        tmp_path (Path): Isolated configuration parent.
    """
    shell = execute_audit_cell(audit_config(tmp_path), enabled=False)
    assert shell.commands == [] and shell.magics == []


def test_existing_output_prevents_another_notebook_run(tmp_path: Path) -> None:
    """Preserve existing or incomplete evidence without automatic resubmission.

    Args:
        tmp_path (Path): Isolated configuration parent.
    """
    config = audit_config(tmp_path)
    (tmp_path / "audit-output").mkdir()
    shell = execute_audit_cell(config, enabled=True)
    assert shell.commands == [] and shell.magics == []


def test_notebook_defaults_are_safe_and_explained() -> None:
    """Keep every setup, live-audit, and export cell skipped during HTML generation."""
    notebook = json.loads((ROOT / "notebooks/54_http_idle_expiry_audit.ipynb").read_text())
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
    assert "inspect_bundle(" in source and "EvaluationBundle(" not in source


def test_default_profile_is_separate_and_short() -> None:
    """Keep the normal service timeout and port separate from the bounded experiment."""
    experiment = HTTPIdleExpiryAudit(ROOT / "configs/http-idle-expiry-audit.yaml")
    normal = ServiceConfig.load(ROOT / "configs/service-cpu-container.yaml")
    assert experiment.settings.base_url == "http://127.0.0.1:8001"
    assert experiment.service_settings.idle_timeout_seconds == 3
    assert normal.idle_timeout_seconds == 600


@pytest.mark.parametrize("refresh_rejected", [False, True])
def test_actual_cpu_routes_detect_invalid_request_ttl_refresh(
    tmp_path: Path, cpu_bundle_dir: Path, monkeypatch: pytest.MonkeyPatch,
    refresh_rejected: bool,
) -> None:
    """Pass actual expiry behavior and reject an injected refresh bug without real sleeping.

    Args:
        tmp_path (Path): Isolated client configuration and output parent.
        cpu_bundle_dir (Path): Random-weight version-1.1 CPU fixture.
        monkeypatch (pytest.MonkeyPatch): Guards for observer restoration and GPU queries.
        refresh_rejected (bool): Whether to inject the incorrect rejected-request refresh policy.
    """
    import torch

    clock = VirtualTime()
    service_class = RefreshingRejectedService if refresh_rejected else SessionService
    service = service_class(ServiceConfig(bundle_dir=cpu_bundle_dir, idle_timeout_seconds=3),
                            clock=clock)
    with TestClient(create_app(service=service)) as client:
        assert client.get("/readyz").status_code == 200
        monkeypatch.setattr(torch, "load", Mock(side_effect=AssertionError("No observer restore")))
        monkeypatch.setattr(RuntimeIdentity, "verify",
                            Mock(side_effect=AssertionError("No observer runtime validation")))
        monkeypatch.setattr(torch.backends.mps, "is_available",
                            Mock(side_effect=AssertionError("No MPS query")))
        monkeypatch.setattr(torch.cuda, "is_available",
                            Mock(side_effect=AssertionError("No CUDA query")))
        experiment = HTTPIdleExpiryAudit(audit_config(tmp_path, cpu_bundle_dir))
        transport = httpx.MockTransport(ApplicationTransport(client))
        if refresh_rejected:
            with pytest.raises(HTTPReplayError) as caught:
                experiment.run(transport=transport, clock=clock, sleep=clock.sleep)
            report_path = caught.value.report_path
            assert report_path is not None
        else:
            report_path = experiment.run(transport=transport, clock=clock, sleep=clock.sleep)
    report = json.loads(report_path.read_text())
    assert report["timing"]["readiness_window_valid"] is True
    assert report["timing"]["timing_window_valid"] is (not refresh_rejected)
    assert clock.delays == [1, 2.5]
    assert report["automatic_retries"] == report["automatic_cleanup_requests"] == 0
    assert report["sensor_events_submitted"] == report["prediction_epochs_requested"] == 0
    if refresh_rejected:
        assert report["status"] == "failed" and report["failed_case"] == "expired_owner_rejected"
        assert report["request_count"] == 5
    else:
        assert report["status"] == "passed" and report["request_count"] == 7
        assert report["completed_cases"] == 6
        assert report["server_reported_integrity"]["weights_unchanged"] is True
