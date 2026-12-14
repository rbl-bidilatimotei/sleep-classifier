import json
from pathlib import Path
from unittest.mock import Mock

import httpx2 as httpx
import pytest
from fastapi.testclient import TestClient
from test_bundle_loader import bundle_dir as bundle_dir
from test_bundle_loader import checkpoint as checkpoint
from test_cpu_bundle_contract import cpu_bundle_dir as cpu_bundle_dir
from test_http_idle_expiry_audit import (
    SyntheticIdleService,
    VirtualClock,
    run_synthetic,
)
from test_http_idle_expiry_audit import (
    idle_config as idle_config,
)
from test_http_idle_notebook import RefreshingRejectedService, VirtualTime, audit_config
from test_http_replay_integration import ApplicationTransport

from sleep_classifier.bundle_runtime import RuntimeIdentity
from sleep_classifier.http_idle_expiry_audit import HTTPIdleExpiryAudit
from sleep_classifier.http_service import create_app
from sleep_classifier.http_transport import HTTPReplayError
from sleep_classifier.service_config import ServiceConfig
from sleep_classifier.service_sessions import SessionService


class DelayedExpiryRequestService(SyntheticIdleService):
    """Delay the final old-owner request until a refreshed deadline would also expire."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Advance only the fifth request, after the earlier readiness window passed.

        Args:
            request (httpx.Request): Outbound audit request.
        """
        if len(self.requests) == 4:
            self.clock.value += 1
        return super().__call__(request)


@pytest.mark.parametrize("mode", ["success", "refresh_rejected"])
def test_late_old_owner_response_is_inconclusive(idle_config: Path, mode: str) -> None:
    """Reject expiry evidence when a final response arrives after both possible deadlines.

    Args:
        idle_config (Path): Complete synthetic audit settings.
        mode (str): Correct expiry or incorrectly refreshed activity policy.
    """
    server = DelayedExpiryRequestService(VirtualClock(), mode=mode)
    with pytest.raises(HTTPReplayError) as caught:
        run_synthetic(idle_config, server)
    assert caught.value.code == "timing_window_missed"
    assert caught.value.report_path is not None
    report = json.loads(caught.value.report_path.read_text())
    assert report["status"] == "failed" and report["request_count"] == 5
    assert report["timing"]["timing_window_valid"] is False
    assert server.starts == 1


class BoundaryExpiryRequestService(SyntheticIdleService):
    """Place the old-owner response on either side of the refreshed-deadline boundary."""

    def __init__(self, clock: VirtualClock, delay: float) -> None:
        """Retain the exact fifth-request delay for deterministic boundary checks.

        Args:
            clock (VirtualClock): Shared synthetic service and observer clock.
            delay (float): Additional elapsed time on the old-owner request.
        """
        super().__init__(clock)
        self.delay = delay


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Delay only the fifth request while preserving the original service contract.

        Args:
            request (httpx.Request): Outbound audit request.
        """
        if len(self.requests) == 4:
            self.clock.value += self.delay
        return super().__call__(request)


@pytest.mark.parametrize("delay", [0.499, 0.5, 0.501])
def test_response_bound_is_strict(idle_config: Path, delay: float) -> None:
    """Allow a timely decisive response and reject equality or lateness.

    Args:
        idle_config (Path): Complete synthetic audit settings.
        delay (float): Fifth-request delay around the remaining half-second margin.
    """
    server = BoundaryExpiryRequestService(VirtualClock(), delay)
    if delay < 0.5:
        report = json.loads(run_synthetic(idle_config, server).read_text())
        assert report["schema_version"] == "1.1.0"
        assert report["timing"]["readiness_window_valid"] is True
        assert report["timing"]["expiry_response_window_valid"] is True
        assert report["timing"]["timing_window_valid"] is True
        timing = report["timing"]
        assert (timing["expired_owner_response_end_seconds"]
                < timing["earliest_possible_refreshed_deadline_seconds"])
    else:
        with pytest.raises(HTTPReplayError, match="timing_window_missed") as caught:
            run_synthetic(idle_config, server)
        assert caught.value.report_path is not None
        report = json.loads(caught.value.report_path.read_text())
        assert report["failed_case"] == "expiry_response_window"
        assert report["completed_cases"] == 4 and report["request_count"] == 5
        assert report["cases"][-1]["passed"] is True


class InterRequestPauseClock(VirtualClock):
    """Pause after readiness observation but before the decisive request starts."""

    def __init__(self) -> None:
        """Create an unbound server monitor and no readiness observations."""
        super().__init__()
        self.server: SyntheticIdleService | None = None
        self.readiness_observed = False


    def now(self) -> float:
        """Insert one client-side pause after the completed fourth HTTP request."""
        if self.server is not None and len(self.server.requests) == 4:
            if self.readiness_observed:
                self.value += 1
            self.readiness_observed = True
        return self.value


def test_late_request_is_stopped_before_transmission(idle_config: Path) -> None:
    """Reject a client-side pause that consumes the remaining proof window.

    Args:
        idle_config (Path): Complete synthetic audit settings.
    """
    clock = InterRequestPauseClock()
    server = SyntheticIdleService(clock)
    clock.server = server
    with pytest.raises(HTTPReplayError, match="timing_window_missed") as caught:
        run_synthetic(idle_config, server)
    assert caught.value.report_path is not None
    report = json.loads(caught.value.report_path.read_text())
    assert report["failed_case"] == "expiry_response_window"
    assert report["request_count"] == len(server.requests) == 4
    assert report["timing"]["readiness_window_valid"] is True
    assert report["timing"]["expired_owner_response_end_seconds"] is None


class DelayedApplicationTransport(ApplicationTransport):
    """Inject a fifth-request arrival or response delay around the actual API routes."""

    def __init__(self, client: TestClient, clock: VirtualTime, delay_after: bool) -> None:
        """Bind deterministic time and the selected transport delay direction.

        Args:
            client (TestClient): Active CPU fixture application.
            clock (VirtualTime): Shared observer and service clock.
            delay_after (bool): Whether to delay after processing instead of before arrival.
        """
        super().__init__(client)
        self.clock = clock
        self.delay_after = delay_after
        self.requests = 0


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Delay only the decisive fifth exchange without opening sockets.

        Args:
            request (httpx.Request): Outbound audit request.
        """
        self.requests += 1
        decisive = self.requests == 5
        if decisive and not self.delay_after:
            self.clock.value += 1
        response = super().__call__(request)
        if decisive and self.delay_after:
            self.clock.value += 1
        return response


@pytest.mark.parametrize("refresh_rejected", [False, True])
@pytest.mark.parametrize("delay_after", [False, True])
def test_actual_cpu_routes_never_pass_a_late_decisive_exchange(
    tmp_path: Path, cpu_bundle_dir: Path, monkeypatch: pytest.MonkeyPatch,
    refresh_rejected: bool, delay_after: bool,
) -> None:
    """Reject delayed real API exchanges with either correct or injected refresh behavior.

    Args:
        tmp_path (Path): Isolated configuration and output parent.
        cpu_bundle_dir (Path): Random-weight CPU fixture bundle.
        monkeypatch (pytest.MonkeyPatch): Guards for observer restoration and GPU queries.
        refresh_rejected (bool): Whether rejected requests incorrectly refresh activity.
        delay_after (bool): Whether delay occurs after API processing instead of before arrival.
    """
    import torch

    clock = VirtualTime()
    service_class = RefreshingRejectedService if refresh_rejected else SessionService
    service = service_class(ServiceConfig(bundle_dir=cpu_bundle_dir, idle_timeout_seconds=3),
                            clock=clock)
    with TestClient(create_app(service=service)) as client:
        monkeypatch.setattr(torch, "load", Mock(side_effect=AssertionError("No observer restore")))
        monkeypatch.setattr(RuntimeIdentity, "verify",
                            Mock(side_effect=AssertionError("No observer runtime validation")))
        monkeypatch.setattr(torch.backends.mps, "is_available",
                            Mock(side_effect=AssertionError("No MPS query")))
        monkeypatch.setattr(torch.cuda, "is_available",
                            Mock(side_effect=AssertionError("No CUDA query")))
        transport = httpx.MockTransport(DelayedApplicationTransport(client, clock, delay_after))
        with pytest.raises(HTTPReplayError) as caught:
            HTTPIdleExpiryAudit(audit_config(tmp_path, cpu_bundle_dir)).run(
                transport=transport, clock=clock, sleep=clock.sleep,
            )
    assert caught.value.report_path is not None
    report = json.loads(caught.value.report_path.read_text())
    assert report["schema_version"] == "1.1.0" and report["status"] == "failed"
    assert report["request_count"] == 5
    assert report["timing"]["timing_window_valid"] is False
    assert report["automatic_retries"] == report["automatic_cleanup_requests"] == 0
