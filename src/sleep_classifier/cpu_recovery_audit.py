import json
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx2 as httpx

from sleep_classifier.bundle_validation import sha256_bytes
from sleep_classifier.http_transport import BoundedJSONTransport, HTTPReplayError
from sleep_classifier.recovering_session_client import RecoveringSessionClient
from sleep_classifier.server_receipts import MAX_RESPONSE_BYTES, RECOVERY_MODE

EVENT_COUNT = 76
LOGGER = logging.getLogger(__name__)


class RecoveryExchangeObserver:
    """Forward an ordered generation and suppress one accepted reply at the selected ordinal."""

    def __init__(
        self, origin: str, send: Callable[[httpx.Request], httpx.Response], target: int | None,
    ) -> None:
        """Bind one loopback service exchange and one optional loss point.

        Args:
            origin (str): Fixed loopback origin for the audit.
            send (Callable[[httpx.Request], httpx.Response]): Single-attempt HTTP exchange.
            target (int | None): Prediction event ordinal, or no fault for the control.
        """
        self._url = httpx.URL(origin + "/v1/events")
        self._send = send
        self._target = target
        self._next = 0
        self.requests = 0
        self.recovered = False
        self._original: tuple[bytes, tuple[tuple[bytes, bytes], ...], bytes] | None = None


    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Forward only the planned start, owned events, and exact deliberate retry.

        Args:
            request (httpx.Request): Outgoing request from the production recovering client.
        """
        if request.method != "POST" or request.url != self._url or self._next >= EVENT_COUNT:
            raise HTTPReplayError("audit_request_outside_plan")
        if request.headers.get("x-event-sequence") != str(self._next):
            raise HTTPReplayError("audit_unplanned_retry_or_sequence")
        identity = (request.content, tuple(request.headers.raw))
        if self._original is not None and identity != self._original[:2]:
            raise HTTPReplayError("audit_retry_identity_mismatch")
        self.requests += 1
        deadline = time.monotonic() + 10
        response = self._send(request)
        if self._next == self._target:
            return self._observe_target(request, response, identity, deadline)
        self._next += 1
        return response


    def _observe_target(
        self, request: httpx.Request, response: httpx.Response,
        identity: tuple[bytes, tuple[tuple[bytes, bytes], ...]], deadline: float,
    ) -> httpx.Response:
        """Verify the original acceptance and compare the recovered response bytes.

        Args:
            request (httpx.Request): Original prediction event or its retry.
            response (httpx.Response): Response obtained from the normal event route.
            identity (tuple[bytes, tuple[tuple[bytes, bytes], ...]]): Body and full header bytes.
            deadline (float): Monotonic deadline for the observer to finish reading.
        """
        replay = self._original is not None
        try:
            body = self._prediction_reply(response, replay, deadline)
            headers = response.headers
        finally:
            response.close()

        if not replay:
            self._original = (*identity, body)
            raise httpx.ReadError("controlled accepted reply loss", request=request)

        assert self._original is not None
        if body != self._original[2]:
            raise HTTPReplayError("audit_receipt_body_changed")
        self._original = None
        self.recovered = True
        self._next += 1
        return httpx.Response(200, headers=headers, content=body)


    @staticmethod
    def _prediction_reply(response: httpx.Response, replay: bool, deadline: float) -> bytes:
        """Read only bounded identity JSON and require an accepted prediction reply.

        Args:
            response (httpx.Response): Successful prediction reply to examine before delivery.
            replay (bool): Whether the server must report a receipt replay.
            deadline (float): Latest observer response-read time.
        """
        BoundedJSONTransport._validate_response_headers(response)
        flag = "true" if replay else "false"
        if (response.status_code != 200
                or response.headers.get_list("x-response-recovery") != [RECOVERY_MODE]
                or response.headers.get_list("x-response-replayed") != [flag]):
            raise HTTPReplayError("audit_prediction_receipt_invalid")
        body = bytearray()
        chunks = (response.content,) if response.is_stream_consumed else response.iter_raw()
        for chunk in chunks:
            if time.monotonic() >= deadline:
                raise HTTPReplayError("audit_prediction_reply_deadline")
            if len(body) + len(chunk) > MAX_RESPONSE_BYTES:
                raise HTTPReplayError("audit_prediction_reply_too_large")
            body.extend(chunk)
        reply = BoundedJSONTransport._decode_response(response, body)
        records = reply.get("records") if type(reply) is dict else None
        if type(records) is not list or not any(
            type(record) is dict and record.get("type") == "prediction" for record in records
        ):
            raise HTTPReplayError("audit_target_has_no_prediction")
        return bytes(body)


class CPURecoveryAudit:
    """Compare two completed generations without saving tokens or raw wire messages."""

    def __init__(
        self, port: int, manifest: dict[str, Any], events: list[dict[str, Any]],
    ) -> None:
        """Select an IPv4 loopback service and the fixed synthetic session.

        Args:
            port (int): Local operator service port.
            manifest (dict[str, Any]): Verified CPU evaluation bundle metadata.
            events (list[dict[str, Any]]): Checked-in synthetic input session.
        """
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid loopback port")
        if (len(events) != EVENT_COUNT or manifest.get("schema_version") != "1.1.0"
                or manifest["runtime"]["validated_device"] != "cpu"):
            raise ValueError("Recovery audit requires the CPU bundle and the 76-event plan")
        self.origin = f"http://127.0.0.1:{port}"
        self.manifest = manifest
        self.events = events


    def run(self, send: Callable[[httpx.Request], httpx.Response]) -> dict[str, Any]:
        """Run control and loss cases and report only validated counters and digests.

        Args:
            send (Callable[[httpx.Request], httpx.Response]): One-shot transport to the service.
        """
        LOGGER.info("Running healthy control: events=%d", EVENT_COUNT)
        control, control_records, target = self._run_case(send, None)
        LOGGER.info("Running response-loss case: prediction sequence=%d", target)
        fault, fault_records, _ = self._run_case(send, target)
        if fault_records != control_records:
            raise HTTPReplayError("audit_record_parity_failed")
        finish = control_records[-1]
        if (finish["predicted_epochs"], finish["skipped_epochs"]) != (2, 1):
            raise HTTPReplayError("audit_unexpected_epoch_counts")
        payload = json.dumps(control_records, sort_keys=True, allow_nan=False).encode()
        return {
            "schema_version": "1.0.0", "status": "passed",
            "scope": "loopback_response_loss_recovery",
            "fault_sequence": target, "control": control, "fault": fault,
            "records_match": True, "records_sha256": sha256_bytes(payload),
            "inputs_sha256": sha256_bytes(json.dumps(self.events, sort_keys=True).encode()),
            "predicted_epochs": 2, "skipped_epochs": 1,
            "server_reported_integrity": finish["integrity"],
        }


    def _run_case(
        self, send: Callable[[httpx.Request], httpx.Response], target: int | None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
        """Complete one generation and check its actual requests and duplicate suppression.

        Args:
            send (Callable[[httpx.Request], httpx.Response]): Fixed single-attempt HTTP exchange.
            target (int | None): Original prediction event selected from the healthy run.
        """
        observer = RecoveryExchangeObserver(self.origin, send, target)
        records: list[dict[str, Any]] = []
        first_prediction = None
        with RecoveringSessionClient(
            self.origin, self.manifest, self.events, transport=httpx.MockTransport(observer),
        ) as client:
            for sequence in range(client.event_count):
                batch = client.submit(sequence)
                if client.submit(sequence):
                    raise HTTPReplayError("audit_duplicate_delivery")
                if first_prediction is None and any(r["type"] == "prediction" for r in batch):
                    first_prediction = sequence
                records.extend(batch)
            expected_retries = int(target is not None)
            if (not client.completed or client.accepted_events != EVENT_COUNT
                    or client.retry_count != expected_retries
                    or observer.requests != EVENT_COUNT + expected_retries
                    or observer.recovered != bool(expected_retries)
                    or first_prediction is None
                    or self.events[first_prediction]["type"] != "watermark"):
                raise HTTPReplayError("audit_case_incomplete")
        return ({
            "accepted_events": EVENT_COUNT, "event_requests": observer.requests,
            "retries": expected_retries, "exact_receipt_recovered": observer.recovered,
            "duplicate_records_released": 0,
        }, records, first_prediction)
