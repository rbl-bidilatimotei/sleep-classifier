import httpx2 as httpx
import pytest
from test_http_transport import FixedReply

from sleep_classifier.http_transport import BoundedJSONTransport, HTTPExchangeError


def test_raw_request_preserves_bytes_and_selected_response_metadata() -> None:
    """Expose recovery fields without serializing the caller's frozen request again."""
    reply = FixedReply(content=b'{"session_token":"private-output"}', headers={
        "Content-Type": "application/json", "X-Response-Recovery": "owned-v1",
        "X-Response-Replayed": "false",
    })
    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(reply),
                      trust_env=False) as client:
        body = b'{ "original" : true }'
        decoded = BoundedJSONTransport(client, 1024).request_bytes(
            "POST", "/v1/events", body, {"X-Session-Token": "private-input"},
        )
    assert reply.requests[0].content == body
    assert decoded.status_code == 200 and decoded.recovery_modes == ("owned-v1",)
    assert decoded.replayed_flags == ("false",)
    assert decoded.decoded == {"session_token": "private-output"}
    assert "private-output" not in repr(decoded)
    assert reply.stream.closed


@pytest.mark.parametrize("status", [200, 400, 403, 409, 422, 429, 500, 503])
def test_decoder_failure_preserves_observed_status(status: int) -> None:
    """Keep an explicit error status available when its JSON response cannot be decoded.

    Args:
        status (int): Successful or failed HTTP status observed before malformed JSON.
    """
    reply = FixedReply(status, b"{")
    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(reply),
                      trust_env=False) as client:
        with pytest.raises(HTTPExchangeError) as caught:
            BoundedJSONTransport(client, 1024).request_bytes("POST", "/v1/events", b"{}")
    assert caught.value.status_code == status and caught.value.code == "response_json_invalid"
    assert len(reply.requests) == 1 and reply.stream.closed


def test_preheader_transport_failure_has_no_invented_http_status() -> None:
    """Retain unknown delivery status without copying a private transport exception message."""
    reply = FixedReply(failure=True)
    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(reply),
                      trust_env=False) as client:
        with pytest.raises(HTTPExchangeError) as caught:
            BoundedJSONTransport(client, 1024).request_bytes("POST", "/v1/events", b"{}")
    assert caught.value.status_code is None
    assert str(caught.value) == "http_transport_failed" and caught.value.__suppress_context__
    assert len(reply.requests) == 1
