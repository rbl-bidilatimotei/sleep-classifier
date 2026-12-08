import math
from copy import deepcopy
from pathlib import Path
from typing import Any

from sleep_classifier.bundle_validation import strict_json_loads
from sleep_classifier.session_protocol import validate_event, validate_output


def _validate_event_sequence(events: list[dict[str, Any]]) -> None:
    """Check every event and the complete session lifecycle before transmission.

    Args:
        events (list[dict[str, Any]]): Complete ordered input session.
    """
    if not events:
        raise ValueError("Replay input is empty")
    for index, event in enumerate(events):
        try:
            validate_event(event)
        except (ValueError, TypeError):
            raise ValueError("Replay input contains an invalid event") from None
        if (event["type"] == "start") != (index == 0):
            raise ValueError("Replay input requires exactly one initial start")
        if (event["type"] == "finish") != (index == len(events) - 1):
            raise ValueError("Replay input requires exactly one final finish")


def load_replay_events(
    path: Path, max_events: int, max_line_bytes: int,
) -> list[dict[str, Any]]:
    """Read and validate a bounded JSONL session before any HTTP request.

    Args:
        path (Path): Input event file.
        max_events (int): Maximum accepted event count.
        max_line_bytes (int): Maximum line size, including its line terminator.
    """
    if any(type(value) is not int or value < 1 for value in (max_events, max_line_bytes)):
        raise ValueError("Replay input limits must be positive integers")
    events: list[dict[str, Any]] = []
    with path.open("rb") as stream:
        while line := stream.readline(max_line_bytes + 1):
            if len(line) > max_line_bytes:
                raise ValueError("Replay input line exceeds its byte limit")
            if len(events) >= max_events:
                raise ValueError("Replay input exceeds its event limit")
            try:
                event = strict_json_loads(line.decode("utf-8"))
                validate_event(event)
            except (ValueError, TypeError, UnicodeError):
                raise ValueError("Replay input contains an invalid event") from None
            events.append(event)
    _validate_event_sequence(events)
    return events


class SessionReplyValidator:
    """Check server-reported session evidence without loading or running a model."""

    def __init__(self, manifest: dict[str, Any], events: list[dict[str, Any]]) -> None:
        """Freeze the verified bundle identity and complete source session.

        Args:
            manifest (dict[str, Any]): Previously verified bundle manifest.
            events (list[dict[str, Any]]): Fully validated replay input.
        """
        _validate_event_sequence(events)
        self._manifest = deepcopy(manifest)
        self._events = deepcopy(events)
        self._token: str | None = None
        self._sequence = 0
        self._watermarks = {"heart_rate": 0.0, "motion": 0.0}
        self._counts = {"prediction": 0, "skipped_epoch": 0}
        self._started = False
        self._summary: dict[str, Any] | None = None


    @property
    def token(self) -> str | None:
        """Return the owner token for the next request header."""
        return self._token


    def _validate_envelope(self, sequence: int, reply: dict[str, Any]) -> None:
        """Check response ownership and strict request sequencing.

        Args:
            sequence (int): Submitted request sequence.
            reply (dict[str, Any]): Decoded server response.
        """
        if type(reply) is not dict or set(reply) != {"session_token", "next_sequence", "records"}:
            raise ValueError("Invalid replay response envelope")
        token = reply["session_token"]
        if (type(token) is not str or not token or len(token) > 128 or not token.isascii()
                or (self._token is not None and token != self._token)):
            raise ValueError("Invalid replay response ownership")
        if (type(reply["next_sequence"]) is not int
                or reply["next_sequence"] != sequence + 1 or type(reply["records"]) is not list):
            raise ValueError("Invalid replay response sequence or records")


    def _validate_identity(self, record: dict[str, Any]) -> None:
        """Match response identifiers to the frozen request and bundle.

        Args:
            record (dict[str, Any]): Schema-validated response record.
        """
        expected = {key: self._manifest[key] for key in ("bundle_id", "artifact_role")}
        expected.update({key: self._events[0][key] for key in ("session_id", "participant_id")})
        if any(record[key] != value for key, value in expected.items()):
            raise ValueError("Replay response identity differs from its source")
        if record["type"] == "session_started" and (
            record["checkpoint_sha256"] != self._manifest["files"]["checkpoint"]["sha256"]
            or record["class_names"] != self._manifest["model"]["class_names"]
        ):
            raise ValueError("Replay response bundle metadata differs from its source")


    @staticmethod
    def _validate_epoch(record: dict[str, Any], counts: dict[str, int], progress: float) -> None:
        """Require contiguous completed epochs within the submitted sensor progress.

        Args:
            record (dict[str, Any]): Schema-validated epoch record.
            counts (dict[str, int]): Current prediction and skip counts.
            progress (float): Latest common watermark or explicit session end.
        """
        if (abs(record["time"] - 30 * sum(counts.values())) > 1e-8
                or record["available_at"] > progress + 1e-8
                or record["watermark_at_emission"] > progress + 1e-8):
            raise ValueError("Replay response violates chronological epoch progress")
        counts[record["type"]] += 1


    @staticmethod
    def _validate_summary(
        record: dict[str, Any], event: dict[str, Any], counts: dict[str, int],
    ) -> None:
        """Match the terminal counters to observed outputs and the session duration.

        Args:
            record (dict[str, Any]): Schema-validated terminal record.
            event (dict[str, Any]): Submitted session finish event.
            counts (dict[str, int]): Observed prediction and skip totals.
        """
        if (event["type"] != "finish"
                or record["predicted_epochs"] != counts["prediction"]
                or record["skipped_epochs"] != counts["skipped_epoch"]
                or record["emitted_epochs"] != math.floor(event["session_end_seconds"] / 30)):
            raise ValueError("Replay terminal counters differ from observed session outputs")


    def accept(
        self, event: dict[str, Any], sequence: int, reply: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Validate one reply and commit protocol state only after all checks pass.

        Args:
            event (dict[str, Any]): Submitted source event.
            sequence (int): Zero-based request sequence.
            reply (dict[str, Any]): Decoded HTTP response envelope.
        """
        if (type(sequence) is not int or sequence != self._sequence
                or sequence >= len(self._events) or self._summary is not None):
            raise ValueError("Replay request sequence is invalid")
        try:
            validate_event(event)
        except (ValueError, TypeError):
            raise ValueError("Replay request differs from its frozen source") from None
        if event != self._events[sequence]:
            raise ValueError("Replay request differs from its frozen source")
        self._validate_envelope(sequence, reply)
        watermarks = self._watermarks.copy()
        if event["type"] == "watermark":
            watermarks[event["sensor"]] = event["time"]
        progress = (event["session_end_seconds"] if event["type"] == "finish"
                    else min(watermarks.values()))
        counts = self._counts.copy()
        started, summary = self._started, self._summary
        records = deepcopy(reply["records"])
        for index, record in enumerate(records):
            try:
                validate_output(record)
            except (ValueError, TypeError):
                raise ValueError("Replay response contains an invalid protocol record") from None
            self._validate_identity(record)
            kind = record["type"]
            if summary is not None:
                raise ValueError("Replay response contains records after session completion")
            if kind == "session_started":
                if started or sequence != 0 or index != 0:
                    raise ValueError("Replay response has an invalid session start")
                started = True
            elif not started:
                raise ValueError("Replay response precedes its session start")
            elif kind in counts:
                self._validate_epoch(record, counts, progress)
            else:
                self._validate_summary(record, event, counts)
                summary = record
        if (not started or (event["type"] == "finish" and summary is None)):
            raise ValueError("Replay response omits a required lifecycle record")
        self._watermarks, self._counts = watermarks, counts
        self._started, self._summary = started, summary
        self._token = reply["session_token"]
        self._sequence += 1
        return deepcopy(records)


    def finish(self) -> dict[str, Any]:
        """Return the validated terminal record after the complete replay."""
        if self._sequence != len(self._events) or self._summary is None:
            raise ValueError("Replay session is incomplete")
        return deepcopy(self._summary)
