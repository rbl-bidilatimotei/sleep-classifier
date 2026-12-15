import json
import math
import secrets
from dataclasses import dataclass, field
from functools import cache
from typing import Any

from sleep_classifier.session_protocol import _schema

RECOVERY_MODE = "owned-v1"
MAX_REQUEST_BYTES = 4096
MAX_RESPONSE_BYTES = 1_048_576
RECEIPT_SECONDS = 30.0
_NUMBER_BYTES = 384


@dataclass(frozen=True)
class ReceiptReply:
    """Carry serialized JSON without exposing its credentials in object representations."""

    body: bytes = field(repr=False)
    replayed: bool = False


@dataclass
class ServerReceipt:
    """Hold one exact owned request and its bounded, process-local successful reply."""

    token: str = field(repr=False)
    sequence: int
    request_body: bytes = field(repr=False)
    deadline: float = 0.0
    reply: ReceiptReply | None = field(default=None, repr=False)


    def matches(self, token: str | None, sequence: int, body: bytes) -> bool:
        """Check ownership before comparing the fixed POST route's exact request bytes.

        Args:
            token (str | None): Validated owner credential supplied by the caller.
            sequence (int): Original owned event sequence.
            body (bytes): Exact bounded identity-encoded JSON bytes.
        """
        return (token is not None and secrets.compare_digest(token, self.token)
                and sequence == self.sequence and body == self.request_body)


class ReplyReservation:
    """Reserve a schema-derived byte bound before any opted-in runner operation."""

    def __init__(self, record_count: int) -> None:
        """Allocate fixed capacity for the envelope and the maximum record count.

        Args:
            record_count (int): Maximum output records for the selected operation.
        """
        if type(record_count) is not int or record_count < 0:
            raise ValueError("Recovery requires a nonnegative record count")
        bound = 2048 + record_count * self.record_bound()
        if bound > MAX_RESPONSE_BYTES:
            raise ValueError("Recovery reply capacity exceeded")
        self.record_count = record_count
        self.encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self.buffer = bytearray(bound)


    @classmethod
    @cache
    def record_bound(cls) -> int:
        """Bound every v1 output shape using fixed strings, arrays, objects, and numeric widths."""
        return max(cls._shape_bound(shape) for shape in _schema("output")["$defs"].values())


    @classmethod
    def _shape_bound(cls, shape: dict[str, Any]) -> int:
        """Conservatively bound trusted schema fields without allocating an output record.

        Args:
            shape (dict[str, Any]): One fixed local v1 schema node.
        """
        if "const" in shape:
            return len(json.dumps(shape["const"], ensure_ascii=True).encode("ascii"))
        if "enum" in shape:
            return max(len(json.dumps(value).encode("ascii")) for value in shape["enum"])
        kind = shape["type"]
        if kind in {"number", "integer"}:
            return _NUMBER_BYTES
        if kind == "string":
            length = shape.get("maxLength")
            if length is None and shape.get("pattern") == "^[0-9a-f]{64}$":
                length = 64
            if type(length) is not int:
                raise ValueError("Recovery requires bounded output strings")
            return 2 + 6 * length
        if kind == "array":
            return 2 + shape["maxItems"] * (1 + cls._shape_bound(shape["items"]))
        if kind == "object" and shape.get("additionalProperties") is False:
            return 2 + sum(len(json.dumps(key)) + 2 + cls._shape_bound(value)
                           for key, value in shape["properties"].items())
        raise ValueError("Recovery requires fixed output shapes")


    def encode(self, response: dict[str, Any]) -> ReceiptReply:
        """Serialize incrementally into reserved capacity and refuse an unexpected overflow.

        Args:
            response (dict[str, Any]): Successful envelope from the fixed runner operation.
        """
        self._check_values(response)
        offset = 0
        for piece in self.encoder.iterencode(response):
            encoded = piece.encode("utf-8")
            end = offset + len(encoded)
            if end > len(self.buffer):
                raise ValueError("Recovery reply exceeded reserved capacity")
            self.buffer[offset:end] = encoded
            offset = end
        return ReceiptReply(bytes(memoryview(self.buffer)[:offset]))


    def _check_values(self, value: Any, depth: int = 0) -> None:
        """Reject unexpected output widths before the encoder can allocate a large chunk.

        Args:
            value (Any): Envelope, record, or bounded primitive value.
            depth (int): Current container depth in the fixed output tree.
        """
        kind = type(value)
        if depth > 6:
            raise ValueError("Recovery output nesting exceeded")
        if kind is str:
            if len(value) > 128:
                raise ValueError("Recovery output string exceeded")
        elif kind is int:
            if value.bit_length() > 1024:
                raise ValueError("Recovery output integer exceeded")
        elif kind is float:
            if not math.isfinite(value):
                raise ValueError("Recovery output number invalid")
        elif kind is dict:
            if len(value) > 32:
                raise ValueError("Recovery output object exceeded")
            for key, entry in value.items():
                if type(key) is not str:
                    raise ValueError("Recovery output key invalid")
                self._check_values(key, depth + 1)
                self._check_values(entry, depth + 1)
        elif kind is list:
            if len(value) > max(self.record_count, 4):
                raise ValueError("Recovery output array exceeded")
            for entry in value:
                self._check_values(entry, depth + 1)
        elif value is not None and kind is not bool:
            raise ValueError("Recovery output type invalid")
