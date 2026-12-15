from typing import Any

from fastapi import Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, Response

from sleep_classifier.bundle_validation import strict_json_loads
from sleep_classifier.server_receipts import MAX_REQUEST_BYTES, RECOVERY_MODE
from sleep_classifier.service_config import ServiceConfig
from sleep_classifier.service_sessions import ServiceError, SessionService


class SessionHTTPController:
    """Decode bounded HTTP input and delegate mutations to the session owner."""

    def __init__(self, config: ServiceConfig, service: SessionService) -> None:
        """Bind immutable settings and the transport-independent session owner.

        Args:
            config (ServiceConfig): Operator-selected input and resource limits.
            service (SessionService): Single-session manager with strict bundle loading.
        """
        self.config = config
        self.service = service


    async def events(self, request: Request) -> Response:
        """Submit one bounded JSON event with its ownership and sequence headers.

        Args:
            request (Request): HTTP request containing one versioned raw-session event.
        """
        try:
            recovery = self._recovery_mode(request)
            sequence = self._sequence(request)
            token = request.headers.get("x-session-token")
            if token is not None and len(token) > 128:
                raise ServiceError(403, "invalid_session_token")
            event, body = await self._read_event(request, recovery)
            if recovery:
                reply = await run_in_threadpool(
                    self.service.submit_recoverable, event, token, sequence, body,
                )
                return Response(reply.body, media_type="application/json", headers={
                    "X-Response-Recovery": RECOVERY_MODE,
                    "X-Response-Replayed": "true" if reply.replayed else "false",
                })
            response = await run_in_threadpool(self.service.submit, event, token, sequence)
            return JSONResponse(response)
        except ServiceError as error:
            return JSONResponse({"error": error.code}, status_code=error.status_code)


    @staticmethod
    def _recovery_mode(request: Request) -> bool:
        """Require one explicit supported mode and unambiguous recovery identity headers.

        Args:
            request (Request): Event request whose route is fixed by the router.
        """
        modes = request.headers.getlist("x-response-recovery")
        if not modes:
            return False
        if modes != [RECOVERY_MODE] or request.url.query:
            raise ServiceError(400, "invalid_recovery_mode")
        headers = ("x-session-token", "x-event-sequence", "content-type",
                   "content-encoding", "content-length")
        if any(len(request.headers.getlist(name)) > 1 for name in headers):
            raise ServiceError(400, "ambiguous_recovery_headers")
        return True


    async def cancel(self, request: Request) -> JSONResponse:
        """Release the current owner's session without claiming successful completion.

        Args:
            request (Request): Request carrying the owner token and next sequence.
        """
        try:
            sequence = self._sequence(request)
            response = await run_in_threadpool(
                self.service.cancel, request.headers.get("x-session-token"), sequence,
            )
            return JSONResponse(response)
        except ServiceError as error:
            return JSONResponse({"error": error.code}, status_code=error.status_code)


    @staticmethod
    def _sequence(request: Request) -> int:
        """Require a bounded canonical decimal sequence header.

        Args:
            request (Request): Request carrying the event sequence.
        """
        value = request.headers.get("x-event-sequence", "")
        if (not value or len(value) > 16 or not value.isascii() or not value.isdecimal()
                or (len(value) > 1 and value.startswith("0"))):
            raise ServiceError(400, "invalid_event_sequence")
        return int(value)


    async def _read_event(
        self, request: Request, recovery: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        """Check content type and byte limits before decoding strict JSON.

        Args:
            request (Request): Streaming request with one event body.
            recovery (bool): Whether the stricter receipt request bound applies.
        """
        limit = min(self.config.max_line_bytes, MAX_REQUEST_BYTES) if recovery else (
            self.config.max_line_bytes
        )
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            raise ServiceError(415, "expected_application_json")
        if request.headers.get("content-encoding", "identity").lower() != "identity":
            raise ServiceError(415, "unsupported_content_encoding")
        length = request.headers.get("content-length")
        if length is not None:
            if not length.isascii() or not length.isdecimal() or len(length) > 16:
                raise ServiceError(400, "invalid_content_length")
            if int(length) > limit:
                raise ServiceError(413, "event_body_too_large")
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > limit:
                raise ServiceError(413, "event_body_too_large")
            body.extend(chunk)
        try:
            event = strict_json_loads(body.decode("utf-8"))
        except (ValueError, UnicodeError, RecursionError) as error:
            raise ServiceError(422, "invalid_json_event") from error
        if type(event) is not dict:
            raise ServiceError(422, "invalid_json_event")
        return event, bytes(body)

