import json
import logging
import math
import threading
import time
from collections.abc import Callable
from types import TracebackType
from typing import Any, Self

import httpx2 as httpx

from sleep_classifier.http_replay_validation import SessionReplyValidator
from sleep_classifier.http_transport import (
    BoundedJSONTransport,
    HTTPExchangeError,
    HTTPJSONReply,
    HTTPReplayError,
)
from sleep_classifier.server_receipts import (
    MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES,
    RECEIPT_SECONDS,
    RECOVERY_MODE,
)
from sleep_classifier.session_protocol import validate_event

LOGGER = logging.getLogger(__name__)
_RETRYABLE = frozenset({"http_transport_failed", "response_json_invalid"})


class RecoveringSessionClient:
    """Own one frozen input plan and release each confirmed event's records at most once."""

    def __init__(
        self, base_url: str, manifest: dict[str, Any], events: list[dict[str, Any]],
        timeout_seconds: float = 10.0, max_response_bytes: int = MAX_RESPONSE_BYTES,
        transport: httpx.MockTransport | None = None, clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Freeze a bounded generation before constructing its single-origin HTTP client.

        Args:
            base_url (str): Explicit HTTP origin without credentials, query, or path state.
            manifest (dict[str, Any]): Caller-verified bundle metadata without model weights.
            events (list[dict[str, Any]]): Complete synthetic or operator-selected session plan.
            timeout_seconds (float): Maximum per-phase socket timeout, at most thirty seconds.
            max_response_bytes (int): JSON response cap, at most one MiB.
            transport (httpx.MockTransport | None): In-memory test seam with no real network.
            clock (Callable[[], float]): Monotonic deadline clock, controlled separately in tests.
        """
        BoundedJSONTransport.validate_origin(base_url)
        if (type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds)
                or not 0 < timeout_seconds <= RECEIPT_SECONDS):
            raise ValueError("timeout_seconds must be finite and between zero and thirty")
        if type(events) is not list or not 1 <= len(events) <= 10000:
            raise ValueError("A recovery plan requires between one and 10000 events")
        if transport is not None and type(transport) is not httpx.MockTransport:
            raise ValueError("Only an in-memory MockTransport can replace the fixed HTTP transport")
        if not callable(clock):
            raise ValueError("clock must be callable")

        self._events, self._bodies = self._freeze_plan(events)
        self._validator: SessionReplyValidator | None = SessionReplyValidator(
            manifest, self._events,
        )
        self._event_count = len(events)

        self._next_sequence = 0
        self._retry_count = 0
        self._phase = "new"
        self._completed = False
        self._clock, self._timeout = clock, float(timeout_seconds)
        self._last_time: float | None = None
        self._lock = threading.Lock()
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout_seconds, trust_env=False,
            follow_redirects=False, headers={"Accept-Encoding": "identity"},
            transport=transport if transport is not None else httpx.HTTPTransport(retries=0),
        )
        try:
            self._transport = BoundedJSONTransport(self._http, max_response_bytes)
        except ValueError:
            self._http.close()
            raise


    @staticmethod
    def _freeze_plan(
        events: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], tuple[bytes, ...]]:
        """Copy flat v1 inputs and serialize each event once within the receipt request limit.

        Args:
            events (list[dict[str, Any]]): Caller-selected complete plan, bounded before copying.
        """
        frozen: list[dict[str, Any]] = []
        bodies: list[bytes] = []
        for event in events:
            RecoveringSessionClient._bound_input(event)
            try:
                validate_event(event)
            except (ValueError, TypeError, RecursionError):
                raise ValueError("Recovery input contains an invalid event") from None
            copied = dict(event)
            body = json.dumps(copied, allow_nan=False).encode("utf-8")
            if len(body) > MAX_REQUEST_BYTES:
                raise ValueError("A recovery event exceeds the fixed request byte limit")
            frozen.append(copied)
            bodies.append(body)
        return frozen, tuple(bodies)


    @staticmethod
    def _bound_input(event: dict[str, Any]) -> None:
        """Limit flat record widths before schema traversal, copying, or string serialization.

        Args:
            event (dict[str, Any]): Uncopied v1 input selected by the caller.
        """
        if type(event) is not dict or len(event) > 8:
            raise ValueError("Recovery requires small flat v1 inputs")
        for key, value in event.items():
            if type(key) is not str or len(key) > 32:
                raise ValueError("Recovery input key exceeds its bound")
            if type(value) is str and len(value) <= 128:
                continue
            if type(value) is int and value.bit_length() <= 1024:
                continue
            if type(value) is float and math.isfinite(value):
                continue
            raise ValueError("Recovery input value exceeds its bound")


    @property
    def event_count(self) -> int:
        """Return the immutable input count without exposing source events."""
        return self._event_count


    @property
    def accepted_events(self) -> int:
        """Return the number of fully validated and committed event replies."""
        return self._next_sequence


    @property
    def retry_count(self) -> int:
        """Return extra owned exchange attempts after an original delivery failure."""
        return self._retry_count


    @property
    def completed(self) -> bool:
        """Report successful validation of the terminal reply, including its integrity record."""
        return self._completed


    def submit(self, sequence: int) -> list[dict[str, Any]]:
        """Send the next frozen event and suppress repeated delivery of confirmed sequences.

        Args:
            sequence (int): Input ordinal within this client instance's single generation.
        """
        if not self._lock.acquire(blocking=False):
            raise HTTPReplayError("client_busy")
        try:
            self._validate_call(sequence)
            if sequence < self._next_sequence:
                return []
            try:
                return self._submit_next(sequence)
            except HTTPReplayError:
                self._stop()
                raise
            except Exception:
                self._stop()
                raise HTTPReplayError("client_failed") from None
            except BaseException:
                self._stop()
                raise
        finally:
            self._lock.release()


    def _validate_call(self, sequence: int) -> None:
        """Reject local misuse before any network operation or sequence deduplication.

        Args:
            sequence (int): Requested frozen input ordinal.
        """
        if self._phase in {"stopped", "closed", "cancelled"}:
            raise HTTPReplayError("client_not_active")
        if (type(sequence) is not int or not 0 <= sequence < self._event_count
                or sequence > self._next_sequence):
            raise HTTPReplayError("client_sequence_invalid")


    def _submit_next(self, sequence: int) -> list[dict[str, Any]]:
        """Validate metadata and records before committing progress or releasing any outputs.

        Args:
            sequence (int): Unacknowledged input ordinal with no concurrent client operation.
        """
        assert self._validator is not None
        deadline = self._now() + RECEIPT_SECONDS
        headers = self._event_headers(sequence)
        reply, attempt = self._exchange_owned(sequence, headers, deadline)
        self._validate_metadata(reply, sequence, attempt)
        try:
            records = self._validator.accept(self._events[sequence], sequence, reply.decoded)
        except (ValueError, TypeError, KeyError, RecursionError):
            raise HTTPReplayError("session_response_invalid") from None
        self._remaining(deadline)
        self._next_sequence += 1
        self._phase = "active"
        if self._next_sequence == self._event_count:
            self._validator.finish()
            self._completed = True
            self._phase = "complete"
            self._clear_private_state()
        LOGGER.debug("Event acknowledged: sequence=%d records=%d", sequence, len(records))
        return records


    def _event_headers(self, sequence: int) -> dict[str, str]:
        """Construct one fixed ownership/header snapshot shared by both allowed attempts.

        Args:
            sequence (int): Original sequence retained across possible recovery.
        """
        assert self._validator is not None
        headers = {"Content-Type": "application/json", "X-Response-Recovery": RECOVERY_MODE,
                   "X-Event-Sequence": str(sequence)}
        if self._validator.token is not None:
            headers["X-Session-Token"] = self._validator.token
        return headers


    def _exchange_owned(
        self, sequence: int, headers: dict[str, str], deadline: float,
    ) -> tuple[HTTPJSONReply, int]:
        """Allow one exact-byte retry only after negotiation and an ambiguous delivery failure.

        Args:
            sequence (int): Original input ordinal, including zero for an unretryable start.
            headers (dict[str, str]): Fixed original header snapshot.
            deadline (float): Original-send recovery deadline, never extended by an attempt.
        """
        for attempt in range(2):
            timeout = min(self._timeout, self._remaining(deadline))
            if attempt:
                self._retry_count += 1
                LOGGER.info("Retrying owned event: sequence=%d attempt=2/2", sequence)
            try:
                reply = self._send(
                    "POST", "/v1/events", self._bodies[sequence], headers, timeout, deadline,
                )
                self._remaining(deadline)
                self._require_success(reply.status_code)
                return reply, attempt
            except HTTPExchangeError as error:
                if error.status_code is not None:
                    self._require_success(error.status_code)
                if (sequence == 0 or attempt == 1 or self._phase != "active"
                        or error.code not in _RETRYABLE):
                    raise HTTPReplayError(error.code) from None
                self._remaining(deadline)
        raise AssertionError("Bounded exchange exhausted without a result")


    def _send(
        self, method: str, path: str, body: bytes | None, headers: dict[str, str], timeout: float,
        deadline: float,
    ) -> HTTPJSONReply:
        """Keep cookie state out of exact requests and their sole possible recovery attempt.

        Args:
            method (str): Fixed event or explicit cancellation operation.
            path (str): Fixed local API route.
            body (bytes | None): Original frozen event bytes or no cancellation body.
            headers (dict[str, str]): Fixed original ownership and sequence headers.
            timeout (float): Remaining per-phase timeout cap.
            deadline (float): Original-send deadline checked during response consumption.
        """
        self._http.cookies.clear()
        try:
            return self._transport.request_bytes(
                method, path, body, headers, timeout, read_deadline=deadline, clock=self._now,
            )
        finally:
            self._http.cookies.clear()


    @staticmethod
    def _require_success(status: int) -> None:
        """Stop on every observed non-200 status, including malformed error response bodies.

        Args:
            status (int): Observed HTTP response status.
        """
        if status != 200:
            raise HTTPReplayError("http_status_" + str(status))


    @staticmethod
    def _validate_metadata(reply: HTTPJSONReply, sequence: int, attempt: int) -> None:
        """Require negotiated mode and a replay flag consistent with the attempted operation.

        Args:
            reply (HTTPJSONReply): Bounded successful response and selected metadata.
            sequence (int): Original input ordinal.
            attempt (int): Zero for the original send, one for its sole permitted retry.
        """
        if reply.recovery_modes != (RECOVERY_MODE,):
            raise HTTPReplayError("recovery_not_negotiated")
        if reply.replayed_flags not in {("false",), ("true",)}:
            raise HTTPReplayError("recovery_metadata_invalid")
        if reply.replayed_flags == ("true",) and (sequence == 0 or attempt == 0):
            raise HTTPReplayError("unexpected_replayed_response")


    def _now(self) -> float:
        """Require finite nondecreasing deadline time without trusting a substituted test clock."""
        value = self._clock()
        if (type(value) not in (int, float) or not math.isfinite(value)
                or (self._last_time is not None and value < self._last_time)):
            raise HTTPReplayError("client_clock_invalid")
        self._last_time = float(value)
        return self._last_time


    def _remaining(self, deadline: float) -> float:
        """Refuse another send or progress commit at the original deadline, including equality.

        Args:
            deadline (float): Original operation deadline in monotonic seconds.
        """
        remaining = deadline - self._now()
        if remaining <= 0:
            raise HTTPReplayError("client_deadline_exceeded")
        return remaining


    def cancel(self) -> None:
        """Attempt explicit cancellation once using only the acknowledged next sequence."""
        if not self._lock.acquire(blocking=False):
            raise HTTPReplayError("client_busy")
        try:
            if self._phase != "active" or self._validator is None:
                raise HTTPReplayError("client_not_active")
            try:
                deadline = self._now() + RECEIPT_SECONDS
                assert self._validator.token is not None
                headers = {"X-Event-Sequence": str(self._next_sequence),
                           "X-Session-Token": self._validator.token}
                reply = self._send(
                    "DELETE", "/v1/session", None, headers, self._timeout, deadline,
                )
                self._remaining(deadline)
                self._require_success(reply.status_code)
                if reply.decoded != {"status": "cancelled"}:
                    raise HTTPReplayError("cancellation_response_invalid")
                self._phase = "cancelled"
                self._clear_private_state()
            except HTTPReplayError:
                self._stop()
                raise
            except Exception:
                self._stop()
                raise HTTPReplayError("client_failed") from None
            except BaseException:
                self._stop()
                raise
        finally:
            self._lock.release()


    def _clear_private_state(self) -> None:
        """Drop retained credentials and input bytes without contacting or cancelling the server."""
        self._validator = None
        self._events = []
        self._bodies = ()


    def _stop(self) -> None:
        """Make an unresolved outcome terminal without speculative cleanup or further I/O."""
        self._phase = "stopped"
        self._clear_private_state()


    def close(self) -> None:
        """Wait for the local operation, then close transport resources without sending cleanup."""
        with self._lock:
            self._phase = "closed"
            self._clear_private_state()
            self._http.close()


    def __enter__(self) -> Self:
        """Return this single-use generation for context-managed transport cleanup."""
        return self


    def __exit__(
        self, exception_type: type[BaseException] | None,
        exception_value: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        """Release local resources after either success or an unresolved delivery failure.

        Args:
            exception_type (type[BaseException] | None): Exception class from the managed block.
            exception_value (BaseException | None): Exception instance, never logged or exported.
            traceback (TracebackType | None): Managed traceback, never logged or exported.
        """
        self.close()
