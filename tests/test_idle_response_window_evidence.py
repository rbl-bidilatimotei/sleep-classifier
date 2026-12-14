from copy import deepcopy
from typing import Any

import pytest

from sleep_classifier.idle_response_window import IdleResponseWindowEvidence


@pytest.fixture
def window_report() -> dict[str, Any]:
    """Provide complete synthetic timing claims without files, transport, or model state."""
    return {
        "schema_version": "1.1.0", "status": "passed",
        "timing": {
            "declared_idle_timeout_seconds": 3.0,
            "planned_probe_offset_seconds": 1.0,
            "planned_readiness_offset_seconds": 3.5,
            "wrong_owner_request_start_seconds": 1.002,
            "wrong_owner_response_end_seconds": 1.01,
            "post_idle_readiness_request_start_seconds": 3.501,
            "post_idle_readiness_response_end_seconds": 3.51,
            "expired_owner_request_start_seconds": 3.515,
            "expired_owner_response_end_seconds": 3.52,
            "earliest_possible_refreshed_deadline_seconds": 4.002,
            "observed_wait_seconds": 3.49,
            "readiness_window_valid": True,
            "expiry_response_window_valid": True,
            "timing_window_valid": True,
        },
    }


def test_complete_response_window_passes_without_mutation(window_report: dict[str, Any]) -> None:
    """Validate complete timing claims while preserving the original decoded object.

    Args:
        window_report (dict[str, Any]): Complete synthetic timing report.
    """
    original = deepcopy(window_report)
    assert IdleResponseWindowEvidence.verify(window_report) is None
    assert window_report == original


@pytest.mark.parametrize("schema", ["1.0.0", "1.2.0", None, True])
def test_legacy_or_unknown_version_is_rejected(
    window_report: dict[str, Any], schema: Any,
) -> None:
    """Refuse to infer the final-response timestamp from legacy or unsupported evidence.

    Args:
        window_report (dict[str, Any]): Complete synthetic timing report.
        schema (Any): Unsupported schema value.
    """
    window_report["schema_version"] = schema
    with pytest.raises(ValueError, match="invalid or incomplete"):
        IdleResponseWindowEvidence.verify(window_report)


@pytest.mark.parametrize("field", [
    "declared_idle_timeout_seconds", "planned_probe_offset_seconds",
    "planned_readiness_offset_seconds", "wrong_owner_request_start_seconds",
    "wrong_owner_response_end_seconds", "post_idle_readiness_request_start_seconds",
    "post_idle_readiness_response_end_seconds", "expired_owner_request_start_seconds",
    "expired_owner_response_end_seconds", "earliest_possible_refreshed_deadline_seconds",
    "observed_wait_seconds", "readiness_window_valid", "expiry_response_window_valid",
    "timing_window_valid",
])
def test_missing_timing_field_is_rejected(window_report: dict[str, Any], field: str) -> None:
    """Require every recorded offset and explicit proof flag.

    Args:
        window_report (dict[str, Any]): Complete synthetic timing report.
        field (str): Required timing field to omit.
    """
    del window_report["timing"][field]
    with pytest.raises(ValueError):
        IdleResponseWindowEvidence.verify(window_report)


@pytest.mark.parametrize("value", [True, False, None, "3.52", [], {}, float("nan"),
                                   float("inf"), -1, 10**1000])
def test_invalid_numeric_offset_is_rejected(window_report: dict[str, Any], value: Any) -> None:
    """Reject nonnumeric, nonfinite, negative, and overflowing numeric observations.

    Args:
        window_report (dict[str, Any]): Complete synthetic timing report.
        value (Any): Invalid final-response offset.
    """
    window_report["timing"]["expired_owner_response_end_seconds"] = value
    with pytest.raises(ValueError):
        IdleResponseWindowEvidence.verify(window_report)


@pytest.mark.parametrize("field", ["readiness_window_valid", "expiry_response_window_valid",
                                    "timing_window_valid"])
@pytest.mark.parametrize("value", [False, 1, None, "true"])
def test_flags_require_actual_true(
    window_report: dict[str, Any], field: str, value: Any,
) -> None:
    """Reject missing proof or integer substitutes for boolean evidence.

    Args:
        window_report (dict[str, Any]): Complete synthetic timing report.
        field (str): Proof flag to replace.
        value (Any): Unsupported flag value.
    """
    window_report["timing"][field] = value
    with pytest.raises(ValueError):
        IdleResponseWindowEvidence.verify(window_report)


@pytest.mark.parametrize("field,value", [
    ("declared_idle_timeout_seconds", 0.9), ("declared_idle_timeout_seconds", 10.1),
    ("planned_probe_offset_seconds", 1.1), ("planned_readiness_offset_seconds", 3.6),
    ("earliest_possible_refreshed_deadline_seconds", 4.1),
    ("wrong_owner_response_end_seconds", 3.0),
    ("post_idle_readiness_request_start_seconds", 2.9),
    ("post_idle_readiness_response_end_seconds", 3.7),
    ("expired_owner_request_start_seconds", 3.5),
    ("expired_owner_response_end_seconds", 3.514),
])
def test_schedule_or_chronology_mismatch_is_rejected(
    window_report: dict[str, Any], field: str, value: float,
) -> None:
    """Reject inconsistent schedules and reordered observations despite green flags.

    Args:
        window_report (dict[str, Any]): Complete synthetic timing report.
        field (str): Timing claim to replace.
        value (float): Inconsistent offset or timeout.
    """
    window_report["timing"][field] = value
    with pytest.raises(ValueError):
        IdleResponseWindowEvidence.verify(window_report)


@pytest.mark.parametrize("offset", [0.0, 0.001, 1.0])
def test_final_response_at_or_after_cutoff_is_rejected(
    window_report: dict[str, Any], offset: float,
) -> None:
    """Keep the decisive bound strict even for an otherwise valid readiness window.

    Args:
        window_report (dict[str, Any]): Complete synthetic timing report.
        offset (float): Delay at or beyond the earliest refreshed deadline.
    """
    timing = window_report["timing"]
    timing["expired_owner_response_end_seconds"] = 4.002 + offset
    with pytest.raises(ValueError):
        IdleResponseWindowEvidence.verify(window_report)


def test_derived_tolerance_cannot_widen_response_window(window_report: dict[str, Any]) -> None:
    """Prevent a tolerated metadata difference from admitting a late decisive response.

    Args:
        window_report (dict[str, Any]): Complete synthetic timing report.
    """
    timing = window_report["timing"]
    timing["earliest_possible_refreshed_deadline_seconds"] += 5e-9
    timing["expired_owner_response_end_seconds"] = 4.002 + 1e-9
    with pytest.raises(ValueError):
        IdleResponseWindowEvidence.verify(window_report)


def test_small_derived_rounding_difference_is_supported(window_report: dict[str, Any]) -> None:
    """Allow representation drift without relaxing the final-response inequality.

    Args:
        window_report (dict[str, Any]): Complete synthetic timing report.
    """
    window_report["timing"]["earliest_possible_refreshed_deadline_seconds"] += 5e-9
    IdleResponseWindowEvidence.verify(window_report)


@pytest.mark.parametrize("status", ["failed", None, True])
def test_unsuccessful_report_is_rejected(window_report: dict[str, Any], status: Any) -> None:
    """Avoid treating partial or failed audits as complete timing proof.

    Args:
        window_report (dict[str, Any]): Complete synthetic timing report.
        status (Any): Unsupported success state.
    """
    window_report["status"] = status
    with pytest.raises(ValueError):
        IdleResponseWindowEvidence.verify(window_report)


@pytest.mark.parametrize("value", [None, [], "private-owner-token"])
def test_invalid_timing_shape_has_sanitized_error(
    window_report: dict[str, Any], value: Any,
) -> None:
    """Keep arbitrary report contents out of validation errors and displayed context.

    Args:
        window_report (dict[str, Any]): Complete synthetic timing report.
        value (Any): Invalid timing object.
    """
    window_report["timing"] = value
    with pytest.raises(ValueError) as caught:
        IdleResponseWindowEvidence.verify(window_report)
    assert str(caught.value) == "Saved idle response-window evidence is invalid or incomplete"
    assert caught.value.__suppress_context__ is True


def test_saved_cutoff_cannot_be_exceeded_within_rounding_tolerance(
    window_report: dict[str, Any],
) -> None:
    """Keep the decisive response below both computed and recorded conservative cutoffs.

    Args:
        window_report (dict[str, Any]): Complete synthetic timing report.
    """
    timing = window_report["timing"]
    timing["earliest_possible_refreshed_deadline_seconds"] -= 5e-9
    timing["expired_owner_response_end_seconds"] = 4.002 - 1e-9
    with pytest.raises(ValueError):
        IdleResponseWindowEvidence.verify(window_report)


def test_total_wait_cannot_exceed_observed_duration(window_report: dict[str, Any]) -> None:
    """Reject a sleep total that contradicts the recorded decisive response time.

    Args:
        window_report (dict[str, Any]): Complete synthetic timing report.
    """
    window_report["timing"]["observed_wait_seconds"] = 100.0
    with pytest.raises(ValueError, match="invalid or incomplete"):
        IdleResponseWindowEvidence.verify(window_report)
