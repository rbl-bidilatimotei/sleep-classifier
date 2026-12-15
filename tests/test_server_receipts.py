import json
from typing import Any
from unittest.mock import Mock

import pytest

from sleep_classifier.server_receipts import (
    MAX_RESPONSE_BYTES,
    ReceiptReply,
    ReplyReservation,
    ServerReceipt,
)


def test_normal_profile_reserves_below_the_receipt_cap() -> None:
    """Keep the normal 128-epoch finish envelope below the fixed one-MiB storage bound."""
    assert 0 < len(ReplyReservation(129).buffer) <= MAX_RESPONSE_BYTES


@pytest.mark.parametrize("count", [-1, True, 1.5, None, 1_000_000])
def test_invalid_or_excessive_capacity_fails_before_allocation(count: Any) -> None:
    """Refuse ambiguous counts and output plans which cannot fit the recovery budget.

    Args:
        count (Any): Invalid or excessive record count.
    """
    with pytest.raises(ValueError):
        ReplyReservation(count)


def test_reservation_accepts_exact_capacity_and_rejects_one_byte_over() -> None:
    """Enforce the byte boundary while writing instead of serializing an oversized whole reply."""
    reservation = ReplyReservation(1)
    response = {"records": [{"value": "a"}]}
    expected = json.dumps(response, separators=(",", ":")).encode()
    reservation.buffer = bytearray(len(expected))
    assert reservation.encode(response).body == expected
    reservation.buffer = bytearray(len(expected) - 1)
    with pytest.raises(ValueError, match="reserved capacity"):
        reservation.encode(response)


@pytest.mark.parametrize("value", ["x" * 129, 1 << 1024, float("nan"), object(), [0] * 5])
def test_unexpected_wide_values_fail_before_encoder_allocation(value: Any) -> None:
    """Bound individual serializer chunks even if an unexpected runner result violates v1 shapes.

    Args:
        value (Any): Unsupported or excessively wide output value.
    """
    reservation = ReplyReservation(1)
    reservation.encoder = Mock()
    with pytest.raises(ValueError):
        reservation.encode({"value": value})
    reservation.encoder.iterencode.assert_not_called()


def test_cyclic_output_fails_before_serialization() -> None:
    """Refuse a malformed recursive output tree without recursion exhaustion."""
    value: list[Any] = []
    value.append(value)
    with pytest.raises(ValueError, match="nesting"):
        ReplyReservation(1).encode({"value": value})


@pytest.mark.parametrize("token,sequence,body,matched", [
    ("private-owner", 1, b"original", True),
    ("wrong-owner", 1, b"original", False),
    (None, 1, b"original", False),
    ("private-owner", 2, b"original", False),
    ("private-owner", 1, b" original", False),
])
def test_receipt_requires_owner_sequence_and_exact_bytes(
    token: str | None, sequence: int, body: bytes, matched: bool,
) -> None:
    """Keep request identity tied to the original owner instead of a body hash alone.

    Args:
        token (str | None): Claimed credential.
        sequence (int): Claimed original sequence.
        body (bytes): Submitted original bytes or changed bytes.
        matched (bool): Whether every identity component matches.
    """
    receipt = ServerReceipt("private-owner", 1, b"original")
    assert receipt.matches(token, sequence, body) is matched


def test_private_receipt_fields_are_absent_from_representations() -> None:
    """Avoid accidental token, input, and prediction disclosure through debug representations."""
    reply = ReceiptReply(b"private-output")
    receipt = ServerReceipt("private-owner", 1, b"private-input", reply=reply)
    combined = repr(reply) + repr(receipt)
    values = ("private-output", "private-owner", "private-input")
    assert not any(value in combined for value in values)


def test_utf8_surrogate_pair_characters_stay_below_string_bound() -> None:
    """Keep the six-byte character bound conservative for UTF-8 output outside the BMP."""
    response = {"records": [{"value": "\U0001f600" * 128}]}
    encoded = ReplyReservation(1).encode(response).body
    assert json.loads(encoded) == response
