import math
from typing import Any

_NUMERIC_FIELDS = (
    "declared_idle_timeout_seconds", "planned_probe_offset_seconds",
    "planned_readiness_offset_seconds", "wrong_owner_request_start_seconds",
    "wrong_owner_response_end_seconds", "post_idle_readiness_request_start_seconds",
    "post_idle_readiness_response_end_seconds", "expired_owner_request_start_seconds",
    "expired_owner_response_end_seconds", "earliest_possible_refreshed_deadline_seconds",
    "observed_wait_seconds",
)
_WINDOW_FLAGS = ("readiness_window_valid", "expiry_response_window_valid", "timing_window_valid")
_DERIVED_TOLERANCE = 1e-8
_ERROR = "Saved idle response-window evidence is invalid or incomplete"


class IdleResponseWindowEvidence:
    """Check saved timing consistency without authenticating identity or HTTP behavior."""

    @classmethod
    def verify(cls, report: dict[str, Any]) -> None:
        """Require complete version-1.1 timing claims and a strict final-response bound.

        Args:
            report (dict[str, Any]): Saved successful audit report with relative monotonic offsets.
        """
        try:
            cls._verify(report)
        except (ValueError, TypeError, KeyError, OverflowError):
            raise ValueError(_ERROR) from None


    @classmethod
    def _verify(cls, report: dict[str, Any]) -> None:
        """Reject legacy or failed evidence before checking the selected timing fields.

        Args:
            report (dict[str, Any]): Untrusted decoded report.
        """
        if (type(report) is not dict or report.get("schema_version") != "1.1.0"
                or report.get("status") != "passed"):
            raise ValueError(_ERROR)
        timing = report.get("timing")
        if type(timing) is not dict or any(timing.get(key) is not True for key in _WINDOW_FLAGS):
            raise ValueError(_ERROR)
        numbers = cls._numbers(timing)
        cls._verify_schedule(numbers)
        cls._verify_chronology(numbers)


    @staticmethod
    def _numbers(timing: dict[str, Any]) -> dict[str, float]:
        """Select finite nonnegative numbers without accepting booleans as offsets.

        Args:
            timing (dict[str, Any]): Timing claims selected from the saved report.
        """
        values: dict[str, float] = {}
        for name in _NUMERIC_FIELDS:
            value = timing[name]
            if type(value) not in (int, float):
                raise ValueError(_ERROR)
            converted = float(value)
            if not math.isfinite(converted) or converted < 0:
                raise ValueError(_ERROR)
            values[name] = converted
        return values


    @staticmethod
    def _verify_schedule(timing: dict[str, float]) -> None:
        """Match planned offsets and cutoff metadata to the declared short timeout.

        Args:
            timing (dict[str, float]): Validated numeric timing values.
        """
        timeout = timing["declared_idle_timeout_seconds"]
        if not 1 <= timeout <= 10:
            raise ValueError(_ERROR)
        expected = {
            "planned_probe_offset_seconds": timeout / 3,
            "planned_readiness_offset_seconds": 7 * timeout / 6,
            "earliest_possible_refreshed_deadline_seconds": (
                timing["wrong_owner_request_start_seconds"] + timeout
            ),
        }
        if any(not math.isclose(timing[key], value, rel_tol=0, abs_tol=_DERIVED_TOLERANCE)
               for key, value in expected.items()):
            raise ValueError(_ERROR)
        if (timing["wrong_owner_request_start_seconds"] + _DERIVED_TOLERANCE
                < timing["planned_probe_offset_seconds"]
                or timing["post_idle_readiness_request_start_seconds"] + _DERIVED_TOLERANCE
                < timing["planned_readiness_offset_seconds"]):
            raise ValueError(_ERROR)


    @staticmethod
    def _verify_chronology(timing: dict[str, float]) -> None:
        """Require ordered observations and reject equality at the decisive cutoff.

        Args:
            timing (dict[str, float]): Validated numeric timing values.
        """
        timeout = timing["declared_idle_timeout_seconds"]
        wrong_start = timing["wrong_owner_request_start_seconds"]
        wrong_end = timing["wrong_owner_response_end_seconds"]
        ready_start = timing["post_idle_readiness_request_start_seconds"]
        ready_end = timing["post_idle_readiness_response_end_seconds"]
        owner_start = timing["expired_owner_request_start_seconds"]
        owner_end = timing["expired_owner_response_end_seconds"]
        cutoff = min(wrong_start + timeout,
                     timing["earliest_possible_refreshed_deadline_seconds"])
        if not (0 <= wrong_start <= wrong_end < timeout <= ready_start <= ready_end
                <= owner_start <= owner_end < cutoff):
            raise ValueError(_ERROR)
        if timing["observed_wait_seconds"] > owner_end:
            raise ValueError(_ERROR)
