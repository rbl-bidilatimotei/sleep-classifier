import json
from collections.abc import Iterator
from typing import Any

import httpx2 as httpx
from http_response_loss_support import InterruptedBody, VirtualClock
from test_http_replay import ReplayServer

TOKEN = "private-session-owner-token"


class DelayedBody(httpx.SyncByteStream):
    """Advance observer time between chunks without a wall-clock delay."""

    def __init__(self, clock: VirtualClock) -> None:
        """Bind deterministic time and minimal stream-consumption evidence.

        Args:
            clock (VirtualClock): Observer clock sharing the client's deadline reference.
        """
        self.clock = clock
        self.consumed = 0
        self.closed = False


    def __iter__(self) -> Iterator[bytes]:
        """Supply bytes slowly enough to exceed the fixed deadline before the body ends."""
        for _ in range(20):
            self.clock.now += 10
            self.consumed += 1
            yield b" "


    def close(self) -> None:
        """Record release when the decoder stops consuming the delayed response."""
        self.closed = True


def manifest() -> dict[str, Any]:
    """Return expected advertised metadata without loading any model or runtime."""
    return {"bundle_id": "synthetic-bundle", "artifact_role": "evaluation_fold",
            "files": {"checkpoint": {"sha256": "a" * 64}},
            "model": {"class_names": ["wake", "light", "deep", "REM"]}}


def plan() -> list[dict[str, Any]]:
    """Return a complete three-event synthetic plan with no prediction epochs."""
    return [{"schema_version": "1.0.0", "type": "start", "session_id": "demo",
             "participant_id": "demo", "session_start_seconds": 0},
            {"schema_version": "1.0.0", "type": "heart_rate", "time": 0, "heart_rate": 60},
            {"schema_version": "1.0.0", "type": "finish", "session_end_seconds": 0}]


class RecoveryPeer:
    """Supply controlled response faults for client policy tests, not server validation."""

    def __init__(self) -> None:
        """Create bounded synthetic request evidence and a deterministic observer clock."""
        self.requests: list[httpx.Request] = []
        self.faults: dict[tuple[str, int, int], str] = {}
        self.attempts: dict[tuple[str, int], int] = {}
        self.accepted: set[int] = set()
        self.clock = VirtualClock()
        self.streams: list[InterruptedBody | DelayedBody] = []


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Apply one selected fault at a known request ordinal without external networking.

        Args:
            request (httpx.Request): Original or sole retry from the production client.
        """
        self.requests.append(request)
        sequence = int(request.headers["X-Event-Sequence"])
        key = (request.method, sequence)
        attempt = self.attempts.get(key, 0) + 1
        self.attempts[key] = attempt
        fault = self.faults.get((*key, attempt), "")
        if fault == "before":
            raise httpx.ConnectError(TOKEN, request=request)
        if fault == "unexpected":
            raise RuntimeError(TOKEN)
        if fault == "interrupt":
            raise KeyboardInterrupt()
        if fault.startswith("status_"):
            return self._status_reply(fault)
        if fault == "redirect":
            return httpx.Response(307, headers={"Location": "https://different.invalid"})

        replayed = request.method == "POST" and sequence in self.accepted
        if request.method == "POST":
            self.accepted.add(sequence)
        if fault in {"after", "late_failure", "slow_failure"}:
            delays = {"late_failure": 30, "slow_failure": 29}
            self.clock.now += delays.get(fault, 0)
            raise httpx.ReadTimeout(TOKEN, request=request)
        if fault == "late_success":
            self.clock.now += 30
        return self._successful_reply(request, sequence, replayed, fault)


    def _status_reply(self, fault: str) -> httpx.Response:
        """Return an explicit rejected status even when its response body fails decoding.

        Args:
            fault (str): Status and optional malformed or interrupted response scenario.
        """
        parts = fault.split("_")
        status = int(parts[1])
        if parts[-1] == "partial":
            stream = InterruptedBody(b'{"error":"private"}')
            self.streams.append(stream)
            return httpx.Response(
                status, stream=stream, headers={"Content-Type": "application/json"},
            )
        body = b"{" if parts[-1] == "invalid" else json.dumps({"error": TOKEN}).encode()
        return httpx.Response(status, content=body, headers={"Content-Type": "application/json"})


    def _successful_reply(
        self, request: httpx.Request, sequence: int, replayed: bool, fault: str,
    ) -> httpx.Response:
        """Return minimal valid lifecycle records or a deliberately invalid response envelope.

        Args:
            request (httpx.Request): Request whose operation selects the synthetic record.
            sequence (int): Original event ordinal.
            replayed (bool): Whether the peer previously accepted this ordinal.
            fault (str): Single metadata, body, or partial-delivery fault.
        """
        if request.method == "DELETE":
            return self._body_reply({"status": "cancelled"}, [], fault)
        records = []
        kind = json.loads(request.content)["type"]
        if kind in {"start", "finish"}:
            records = [ReplayServer._record(0 if kind == "start" else 1)]
        body = {"session_token": TOKEN, "next_sequence": sequence + 1, "records": records}
        if fault == "wrong_token":
            body["session_token"] = "foreign-owner"
        elif fault == "wrong_sequence":
            body["next_sequence"] = sequence + 2
        elif fault == "invalid_record":
            body["records"] = [{"private": TOKEN}]
        elif fault == "wrong_bundle":
            body["records"] = [dict(ReplayServer._record(1), bundle_id="wrong")]
        headers = [("X-Response-Recovery", "owned-v1"),
                   ("X-Response-Replayed", "true" if replayed else "false")]
        headers = self._metadata(headers, fault)
        return self._body_reply(body, headers, fault)


    @staticmethod
    def _metadata(headers: list[tuple[str, str]], fault: str) -> list[tuple[str, str]]:
        """Inject recovery-header failures without changing the synthetic server acceptance count.

        Args:
            headers (list[tuple[str, str]]): Normal mode and replay metadata.
            fault (str): Selected metadata corruption.
        """
        if fault == "missing_mode":
            return headers[1:]
        if fault == "wrong_mode":
            return [("X-Response-Recovery", "owned-v2"), headers[1]]
        if fault == "duplicate_mode":
            return [*headers, headers[0]]
        if fault == "wide_mode":
            return [("X-Response-Recovery", "x" * 33), headers[1]]
        if fault == "missing_flag":
            return headers[:1]
        if fault == "wrong_flag":
            return [headers[0], ("X-Response-Replayed", "maybe")]
        if fault == "first_replayed":
            return [headers[0], ("X-Response-Replayed", "true")]
        return headers


    def _body_reply(
        self, body: dict[str, Any], headers: list[tuple[str, str]], fault: str,
    ) -> httpx.Response:
        """Stream a controlled body and preserve a private cookie only to test client isolation.

        Args:
            body (dict[str, Any]): Synthetic successful envelope or cancellation record.
            headers (list[tuple[str, str]]): Selected recovery metadata.
            fault (str): Optional body corruption or stream interruption.
        """
        headers = [*headers, ("Content-Type", "application/json"), ("Set-Cookie", "private=secret")]
        content = json.dumps(body).encode()
        if fault == "partial":
            stream = InterruptedBody(content)
            self.streams.append(stream)
            return httpx.Response(200, stream=stream, headers=headers)
        if fault == "slow_body":
            delayed = DelayedBody(self.clock)
            self.streams.append(delayed)
            return httpx.Response(200, stream=delayed, headers=headers)
        if fault == "invalid_json":
            content = b"{"
        elif fault == "oversize":
            content = b" " * 1025
        elif fault == "wrong_media":
            headers = [(key, value) for key, value in headers if key != "Content-Type"]
            headers.append(("Content-Type", "text/plain"))
        elif fault == "encoding":
            headers.append(("Content-Encoding", "gzip"))
        return httpx.Response(200, stream=httpx.ByteStream(content), headers=headers)
