import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx2 as httpx

from sleep_classifier.bundle_validation import strict_json_loads


class HTTPReplayError(Exception):
    """Expose a stable client error without sensor payloads or ownership credentials."""

    def __init__(self, code: str, report_path: Path | None = None) -> None:
        """Retain a safe error code and any published partial evidence.

        Args:
            code (str): Stable failure identifier.
            report_path (Path | None): Evidence retained after session mutation began.
        """
        super().__init__(code)
        self.code = code
        self.report_path = report_path


class HTTPExchangeError(HTTPReplayError):
    """Retain an observed status so malformed error replies cannot trigger recovery."""

    def __init__(self, code: str, status_code: int | None) -> None:
        """Keep only a safe code and the status received before response decoding failed.

        Args:
            code (str): Stable failure identifier without private request or response data.
            status_code (int | None): Observed status, absent before response headers arrive.
        """
        super().__init__(code)
        self.status_code = status_code


@dataclass(frozen=True)
class HTTPJSONReply:
    """Expose bounded JSON and selected recovery metadata without private debug representations."""

    status_code: int
    decoded: Any = field(repr=False)
    recovery_modes: tuple[str, ...] = field(default=(), repr=False)
    replayed_flags: tuple[str, ...] = field(default=(), repr=False)


class BoundedJSONTransport:
    """Decode bounded HTTP JSON without retaining credentials or interpreting status policy."""

    def __init__(self, client: httpx.Client, max_response_bytes: int) -> None:
        """Bind an explicitly configured HTTP client and response byte limit.

        Args:
            client (httpx.Client): Caller-owned transport with retries and redirects disabled.
            max_response_bytes (int): Maximum accepted identity-encoded response bytes.
        """
        if type(max_response_bytes) is not int or not 0 < max_response_bytes <= 1048576:
            raise ValueError("max_response_bytes must be an integer between one and 1048576")
        self.client = client
        self.max_response_bytes = max_response_bytes


    @staticmethod
    def validate_origin(value: Any) -> None:
        """Accept only an explicit HTTP origin without credentials or URL-carried state.

        Args:
            value (Any): Operator-provided origin.
        """
        if type(value) is not str or any(character.isspace() for character in value):
            raise ValueError("base_url must be an HTTP origin")
        try:
            parsed = urlsplit(value)
            port = parsed.port
        except ValueError:
            raise ValueError("base_url must contain a valid host and port") from None
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username is not None or parsed.password is not None
                or parsed.path not in {"", "/"} or parsed.query or parsed.fragment
                or (port is not None and not 0 < port <= 65535)):
            raise ValueError("base_url must contain only an HTTP scheme, host, and optional port")


    def request(
        self, method: str, path: str, event: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, Any]:
        """Return the HTTP status and bounded JSON without retries or reflected transport errors.

        Args:
            method (str): HTTP operation selected by the caller.
            path (str): Fixed local API path selected by the caller.
            event (dict[str, Any] | None): Optional prevalidated event body.
            headers (dict[str, str] | None): Request headers held only by the caller.
        """
        content = None if event is None else json.dumps(event, allow_nan=False).encode("utf-8")
        try:
            with self.client.stream(method, path, content=content, headers=headers,
                                    follow_redirects=False) as response:
                self._validate_response_headers(response)
                data = self._read_response(response)
                return response.status_code, self._decode_response(response, data)
        except httpx.HTTPError:
            raise HTTPReplayError("http_transport_failed") from None


    def request_bytes(
        self, method: str, path: str, content: bytes | None = None,
        headers: dict[str, str] | None = None, timeout_seconds: float | None = None,
        read_deadline: float | None = None, clock: Callable[[], float] = time.monotonic,
    ) -> HTTPJSONReply:
        """Send exact bytes once and retain status plus bounded recovery metadata.

        Args:
            method (str): Caller-selected HTTP operation.
            path (str): Fixed API path selected by the caller.
            content (bytes | None): Previously serialized bytes, reused unchanged for recovery.
            headers (dict[str, str] | None): Ownership and protocol headers held only in memory.
            timeout_seconds (float | None): Per-phase timeout override, or the client default.
            read_deadline (float | None): Optional original-send deadline checked between reads.
            clock (Callable[[], float]): Clock sharing the deadline's monotonic reference.
        """
        status = None
        options = {} if timeout_seconds is None else {"timeout": timeout_seconds}
        try:
            with self.client.stream(method, path, content=content, headers=headers,
                                    follow_redirects=False, **options) as response:
                status = response.status_code
                self._validate_response_headers(response)
                modes = self._recovery_header(response, "x-response-recovery")
                flags = self._recovery_header(response, "x-response-replayed")
                data = self._read_response(response, read_deadline, clock)
                return HTTPJSONReply(status, self._decode_response(response, data), modes, flags)
        except HTTPReplayError as error:
            raise HTTPExchangeError(error.code, status) from None
        except httpx.HTTPError:
            raise HTTPExchangeError("http_transport_failed", status) from None


    @staticmethod
    def _recovery_header(response: httpx.Response, name: str) -> tuple[str, ...]:
        """Keep a single small recovery field without interpreting its advertised capability.

        Args:
            response (httpx.Response): Open HTTP reply whose body remains bounded separately.
            name (str): Known recovery metadata header.
        """
        values = response.headers.get_list(name)
        if len(values) > 1 or any(len(value) > 32 for value in values):
            raise HTTPReplayError("response_recovery_headers_invalid")
        return tuple(values)


    @staticmethod
    def _validate_response_headers(response: httpx.Response) -> None:
        """Reject redirects and formats that could bypass bounded identity JSON decoding.

        Args:
            response (httpx.Response): Open streamed HTTP reply.
        """
        if 300 <= response.status_code < 400:
            raise HTTPReplayError("redirect_rejected")
        encoding = response.headers.get("content-encoding", "identity")
        if encoding.strip().lower() != "identity":
            raise HTTPReplayError("response_encoding_rejected")


    @staticmethod
    def _decode_response(response: httpx.Response, data: bytearray) -> Any:
        """Decode the bounded body after its media type passes the JSON contract.

        Args:
            response (httpx.Response): Streamed reply whose body passed the byte bound.
            data (bytearray): Exact identity-encoded response bytes.
        """
        media_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
        if media_type.strip() != "application/json":
            raise HTTPReplayError("response_content_type_invalid")
        try:
            return strict_json_loads(data.decode("utf-8"))
        except (ValueError, UnicodeError, RecursionError):
            raise HTTPReplayError("response_json_invalid") from None


    def _read_response(
        self, response: httpx.Response, deadline: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> bytearray:
        """Read at most the configured response bytes before JSON decoding.

        Args:
            response (httpx.Response): Identity-encoded streamed HTTP reply.
            deadline (float | None): Optional original deadline for bounded client recovery.
            clock (Callable[[], float]): Deadline clock, unused when no deadline is supplied.
        """
        data = bytearray()
        if deadline is not None and clock() >= deadline:
            raise HTTPReplayError("client_deadline_exceeded")
        for chunk in response.iter_bytes():
            if deadline is not None and clock() >= deadline:
                raise HTTPReplayError("client_deadline_exceeded")
            if len(data) + len(chunk) > self.max_response_bytes:
                raise HTTPReplayError("response_too_large")
            data.extend(chunk)
        return data
