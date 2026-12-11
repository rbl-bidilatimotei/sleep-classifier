import json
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


    def _read_response(self, response: httpx.Response) -> bytearray:
        """Read at most the configured response bytes before JSON decoding.

        Args:
            response (httpx.Response): Identity-encoded streamed HTTP reply.
        """
        data = bytearray()
        for chunk in response.iter_bytes():
            if len(data) + len(chunk) > self.max_response_bytes:
                raise HTTPReplayError("response_too_large")
            data.extend(chunk)
        return data
