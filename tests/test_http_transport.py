import json
from collections.abc import Iterator
from typing import Any

import httpx2 as httpx
import pytest

from sleep_classifier.http_transport import BoundedJSONTransport, HTTPReplayError

SECRET = "private-test-session-token"


class CountingStream(httpx.SyncByteStream):
    """Record how much of a synthetic response stream the decoder consumes."""

    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        """Retain deterministic chunks without a socket or model dependency.

        Args:
            chunks (tuple[bytes, ...]): Encoded response pieces.
        """
        self.chunks = chunks
        self.consumed = 0
        self.closed = False


    def __iter__(self) -> Iterator[bytes]:
        """Yield the configured chunks and record each consumed piece."""
        for chunk in self.chunks:
            self.consumed += 1
            yield chunk


    def close(self) -> None:
        """Record stream closure without performing external operations."""
        self.closed = True


class FixedReply:
    """Serve one bounded synthetic reply and record outbound requests in test memory."""

    def __init__(
        self, status: int = 200, content: bytes = b"{}",
        headers: dict[str, str] | None = None, chunks: tuple[bytes, ...] | None = None,
        failure: bool = False,
    ) -> None:
        """Select status, encoded content, and optional transport failure.

        Args:
            status (int): HTTP status returned to the caller.
            content (bytes): Default single-chunk response body.
            headers (dict[str, str] | None): Replacement response headers.
            chunks (tuple[bytes, ...] | None): Explicit streamed response pieces.
            failure (bool): Whether to raise a transport error containing a private value.
        """
        self.status = status
        self.headers = headers if headers is not None else {"Content-Type": "application/json"}
        self.stream = CountingStream(chunks if chunks is not None else (content,))
        self.failure = failure
        self.requests: list[httpx.Request] = []


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Respond through MockTransport without contacting a server.

        Args:
            request (httpx.Request): Outbound request held only in test memory.
        """
        self.requests.append(request)
        if self.failure:
            raise httpx.ReadTimeout(SECRET, request=request)
        return httpx.Response(self.status, stream=self.stream, headers=self.headers)


@pytest.mark.parametrize("status", [200, 201, 400, 403, 409, 422, 500, 503])
def test_decoded_status_remains_a_caller_policy(status: int) -> None:
    """Keep expected rejection codes available to lifecycle audits without transport exceptions.

    Args:
        status (int): Successful or unsuccessful HTTP status.
    """
    reply = FixedReply(status, b'{"error":"session_owner"}')
    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(reply),
                      trust_env=False, follow_redirects=False) as client:
        result = BoundedJSONTransport(client, 1024).request("DELETE", "/v1/session")
    assert result == (status, {"error": "session_owner"})
    assert len(reply.requests) == 1 and reply.stream.closed


def test_request_headers_and_finite_event_are_preserved() -> None:
    """Pass ownership and event bytes without retaining them in the decoder instance."""
    reply = FixedReply()
    event = {"type": "finish", "session_end_seconds": 0}
    headers = {"Content-Type": "application/json", "X-Session-Token": SECRET,
               "X-Event-Sequence": "1"}
    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(reply),
                      trust_env=False) as client:
        decoder = BoundedJSONTransport(client, 1024)
        assert decoder.request("POST", "/v1/events", event, headers) == (200, {})
        assert set(vars(decoder)) == {"client", "max_response_bytes"}
    request = reply.requests[0]
    assert request.method == "POST" and request.url.path == "/v1/events"
    assert json.loads(request.content) == event
    assert request.headers["X-Session-Token"] == SECRET
    assert request.headers["X-Event-Sequence"] == "1"


@pytest.mark.parametrize("headers,code", [
    ({"Content-Type": "text/plain"}, "response_content_type_invalid"),
    ({}, "response_content_type_invalid"),
    ({"Content-Type": "application/json", "Content-Encoding": "gzip"},
     "response_encoding_rejected"),
])
def test_response_format_failures_have_safe_codes(headers: dict[str, str], code: str) -> None:
    """Reject unsupported formats without reflecting response contents.

    Args:
        headers (dict[str, str]): Unsupported response format.
        code (str): Stable safe error identifier.
    """
    reply = FixedReply(content=SECRET.encode(), headers=headers)
    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(reply),
                      trust_env=False) as client:
        with pytest.raises(HTTPReplayError) as caught:
            BoundedJSONTransport(client, 1024).request("GET", "/readyz")
    assert caught.value.code == code and SECRET not in str(caught.value)
    assert reply.stream.closed
    if code == "response_encoding_rejected":
        assert reply.stream.consumed == 0


@pytest.mark.parametrize("content", [
    b'{"key":1,"key":2}', b'{"value":NaN}', b'{"value":Infinity}', b'{', b'\xff', b'',
])
def test_strict_json_rejects_malformed_values(content: bytes) -> None:
    """Keep duplicate keys, nonfinite numbers, invalid UTF-8, and malformed JSON out.

    Args:
        content (bytes): Invalid JSON response bytes.
    """
    reply = FixedReply(content=content)
    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(reply),
                      trust_env=False) as client:
        with pytest.raises(HTTPReplayError, match="response_json_invalid"):
            BoundedJSONTransport(client, 1024).request("GET", "/readyz")
    assert reply.stream.closed


def test_stream_bound_stops_before_reading_remaining_chunks() -> None:
    """Reject oversized streamed data without consuming later chunks or interpreting status."""
    reply = FixedReply(chunks=(b" " * 4, b" " * 5, b"not consumed"))
    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(reply),
                      trust_env=False) as client:
        with pytest.raises(HTTPReplayError, match="response_too_large"):
            BoundedJSONTransport(client, 8).request("GET", "/readyz")
    assert reply.stream.consumed == 2 and reply.stream.closed


def test_exact_byte_bound_accepts_complete_json() -> None:
    """Permit a complete identity JSON body whose size equals the selected bound."""
    reply = FixedReply(chunks=(b"{", b"}"))
    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(reply),
                      trust_env=False) as client:
        assert BoundedJSONTransport(client, 2).request("GET", "/readyz") == (200, {})


def test_redirect_is_never_followed_even_if_client_default_allows_it() -> None:
    """Reject a redirect before consuming its body or sending a second request."""
    reply = FixedReply(302, SECRET.encode(), {"Location": "https://secret.invalid"})
    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(reply),
                      trust_env=False, follow_redirects=True) as client:
        with pytest.raises(HTTPReplayError, match="redirect_rejected"):
            BoundedJSONTransport(client, 1024).request("GET", "/readyz")
    assert len(reply.requests) == 1 and reply.stream.consumed == 0 and reply.stream.closed


def test_transport_failure_is_sanitized_without_retry() -> None:
    """Discard underlying exception text and leave ambiguous requests unretried."""
    reply = FixedReply(failure=True)
    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(reply),
                      trust_env=False) as client:
        with pytest.raises(HTTPReplayError) as caught:
            BoundedJSONTransport(client, 1024).request("POST", "/v1/events", {"type": "finish"})
    assert caught.value.code == "http_transport_failed"
    assert caught.value.__suppress_context__ is True
    assert SECRET not in str(caught.value) and len(reply.requests) == 1


@pytest.mark.parametrize("limit", [True, False, 0, -1, 1.5, 1048577, None])
def test_response_bound_requires_a_small_positive_integer(limit: Any) -> None:
    """Reject ambiguous or excessive response budgets before any HTTP request.

    Args:
        limit (Any): Unsupported byte bound.
    """
    reply = FixedReply()
    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(reply),
                      trust_env=False) as client:
        with pytest.raises(ValueError, match="max_response_bytes"):
            BoundedJSONTransport(client, limit)
    assert reply.requests == []


@pytest.mark.parametrize("origin", [
    None, "ftp://localhost", "http://name:secret@localhost", "http://localhost/path",
    "http://localhost?secret=1", "http://localhost#secret", "http://localhost:0",
    "http://localhost:65536", "http://local host", "http://[invalid", "",
])
def test_origin_excludes_url_carried_state(origin: Any) -> None:
    """Reject nonorigins without reflecting credentials or query values.

    Args:
        origin (Any): Unsupported origin value.
    """
    with pytest.raises(ValueError):
        BoundedJSONTransport.validate_origin(origin)


@pytest.mark.parametrize("origin", [
    "http://127.0.0.1:8000", "https://localhost", "http://[::1]:8000/",
])
def test_origin_accepts_explicit_http_roots(origin: str) -> None:
    """Allow HTTP and HTTPS roots with a valid optional port.

    Args:
        origin (str): Supported explicit origin.
    """
    BoundedJSONTransport.validate_origin(origin)
