import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from sleep_classifier.http_replay_validation import SessionReplyValidator, load_replay_events


def _event(kind: str, **fields: Any) -> dict[str, Any]:
    """Construct one synthetic input event.

    Args:
        kind (str): Protocol input type.
        fields (Any): Type-specific input fields.
    """
    return {"schema_version": "1.0.0", "type": kind, **fields}


def _events() -> list[dict[str, Any]]:
    """Create a session with one completed epoch."""
    return [
        _event("start", session_id="demo", participant_id="demo", session_start_seconds=0),
        _event("watermark", sensor="heart_rate", time=30),
        _event("watermark", sensor="motion", time=30),
        _event("finish", session_end_seconds=30),
    ]


def _manifest() -> dict[str, Any]:
    """Create the verified identity subset required by the reply validator."""
    return {"bundle_id": "synthetic", "artifact_role": "evaluation_fold",
            "files": {"checkpoint": {"sha256": "a" * 64}},
            "model": {"class_names": ["wake", "light", "deep", "REM"]}}


def _record(kind: str) -> dict[str, Any]:
    """Construct a valid protocol output for the synthetic session.

    Args:
        kind (str): Output record type.
    """
    record = {"schema_version": "1.0.0", "type": kind, "session_id": "demo",
              "participant_id": "demo", "bundle_id": "synthetic",
              "artifact_role": "evaluation_fold"}
    if kind == "session_started":
        record.update(checkpoint_sha256="a" * 64, coverage_profile="moderate-v1",
                      class_names=["wake", "light", "deep", "REM"])
    elif kind == "prediction":
        record.update(time=0, available_at=30, watermark_at_emission=30, segment_id=0,
                      prediction=1, stage="light", probabilities=[0.1, 0.6, 0.2, 0.1],
                      history_epochs=1, reset_reason="participant_change")
    elif kind == "skipped_epoch":
        record.update(time=0, available_at=30, watermark_at_emission=30, segment_id=-1,
                      reason="insufficient_sensor_coverage", coverage={
                          "heart_sample_count": 0, "heart_occupied_bin_fraction": 0,
                          "heart_largest_observation_gap": 30, "motion_sample_count": 0,
                          "motion_occupied_bin_fraction": 0,
                          "motion_largest_observation_gap": 30})
    else:
        record.update(emitted_epochs=1, predicted_epochs=1, skipped_epochs=0,
                      duplicate_events=0, discarded_tail_events=0, peak_buffered_events=0,
                      max_buffered_events=100, integrity={"state_sha256": "b" * 64,
                      "weights_unchanged": True, "evaluation_mode": True,
                      "gradients_created": False})
    return record


def _reply(sequence: int, *records: dict[str, Any]) -> dict[str, Any]:
    """Construct an owner response envelope.

    Args:
        sequence (int): Request sequence.
        records (dict[str, Any]): Protocol outputs.
    """
    return {"session_token": "secret-owner", "next_sequence": sequence + 1,
            "records": list(records)}


def _started() -> SessionReplyValidator:
    """Create a validator with its first source event accepted."""
    validator = SessionReplyValidator(_manifest(), _events())
    validator.accept(_events()[0], 0, _reply(0, _record("session_started")))
    return validator


def test_load_source_example() -> None:
    """Accept the complete bounded example without model imports."""
    events = load_replay_events(Path("examples/raw-session/session.jsonl"), 100, 4096)
    assert len(events) == 76
    assert events[0]["type"] == "start"
    assert events[-1]["type"] == "finish"


@pytest.mark.parametrize("content", [b"", b"\n", b"\xff", b'{"type":"start","type":"finish"}',
                                     b'{"heart_rate":NaN}', b'{"label":1}'])
def test_invalid_input_rejected(tmp_path: Path, content: bytes) -> None:
    """Reject malformed input before a caller can send events.

    Args:
        tmp_path (Path): Temporary test directory.
        content (bytes): Invalid input bytes.
    """
    path = tmp_path / "events.jsonl"
    path.write_bytes(content)
    with pytest.raises(ValueError):
        load_replay_events(path, 10, 1024)


@pytest.mark.parametrize("max_events,max_line_bytes", [(3, 4096), (10, 5), (True, 100), (1, 0)])
def test_input_bounds(tmp_path: Path, max_events: int, max_line_bytes: int) -> None:
    """Reject event, line, and invalid limit values.

    Args:
        tmp_path (Path): Temporary test directory.
        max_events (int): Configured event bound.
        max_line_bytes (int): Configured line bound.
    """
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in _events()))
    with pytest.raises(ValueError):
        load_replay_events(path, max_events, max_line_bytes)


@pytest.mark.parametrize("events", [_events()[1:], _events()[:-1],
                                    [_events()[0], _events()[0], _events()[-1]],
                                    [_events()[0], _events()[-1], _events()[-1]]])
def test_input_lifecycle(events: list[dict[str, Any]]) -> None:
    """Require exactly one initial start and one final finish.

    Args:
        events (list[dict[str, Any]]): Invalid source lifecycle.
    """
    with pytest.raises(ValueError):
        SessionReplyValidator(_manifest(), events)


def test_complete_replay_is_token_free_and_defensively_copied() -> None:
    """Accept completed predictions without exposing ownership in persisted records."""
    events, manifest = _events(), _manifest()
    validator = SessionReplyValidator(manifest, events)
    events[0]["participant_id"] = "changed"
    manifest["bundle_id"] = "changed"
    replies = [_reply(0, _record("session_started")), _reply(1),
               _reply(2, _record("prediction")), _reply(3, _record("session_finished"))]
    records = []
    for index, event in enumerate(_events()):
        records.extend(validator.accept(event, index, replies[index]))
    assert validator.token == "secret-owner"
    assert "secret-owner" not in json.dumps(records)
    summary = validator.finish()
    summary["emitted_epochs"] = 100
    assert validator.finish()["emitted_epochs"] == 1
    assert replies[0]["records"][0]["participant_id"] == "demo"


@pytest.mark.parametrize("field,value", [("bundle_id", "wrong"), ("participant_id", "wrong"),
                                          ("checkpoint_sha256", "b" * 64),
                                          ("class_names", ["REM", "light", "deep", "wake"])])
def test_wrong_bundle_identity(field: str, value: Any) -> None:
    """Reject mismatched bundle or session identity.

    Args:
        field (str): Changed response field.
        value (Any): Replacement field value.
    """
    validator = SessionReplyValidator(_manifest(), _events())
    record = _record("session_started")
    record[field] = value
    with pytest.raises(ValueError):
        validator.accept(_events()[0], 0, _reply(0, record))
    assert validator.token is None


@pytest.mark.parametrize("case", ["sequence", "bool_sequence", "token", "extra", "next", "records"])
def test_invalid_envelope(case: str) -> None:
    """Reject malformed ownership and sequence envelopes without leaking tokens.

    Args:
        case (str): Envelope mutation to check.
    """
    validator = _started()
    reply = _reply(1)
    sequence = 1
    if case == "sequence":
        sequence = 2
    elif case == "bool_sequence":
        sequence = True
    elif case == "token":
        reply["session_token"] = "other-secret"
    elif case == "extra":
        reply["secret-owner"] = 1
    elif case == "next":
        reply["next_sequence"] = True
    else:
        reply["records"] = {}
    with pytest.raises(ValueError) as error:
        validator.accept(_events()[1], sequence, reply)
    assert "secret" not in str(error.value)
    validator.accept(_events()[1], 1, _reply(1))


def test_mutated_source_rejected() -> None:
    """Reject changes to the previously validated source input."""
    validator = _started()
    event = deepcopy(_events()[1])
    event["time"] = 60
    with pytest.raises(ValueError):
        validator.accept(event, 1, _reply(1))


@pytest.mark.parametrize("case", ["early", "epoch", "future_watermark", "probabilities", "label"])
def test_invalid_epoch_is_transactional(case: str) -> None:
    """Reject invalid epoch evidence and allow a corrected reply at the same sequence.

    Args:
        case (str): Invalid epoch mutation.
    """
    validator = _started()
    record = _record("prediction")
    index = 1 if case == "early" else 2
    if index == 2:
        validator.accept(_events()[1], 1, _reply(1))
    if case == "epoch":
        record.update(time=30, available_at=60, watermark_at_emission=60)
    elif case == "future_watermark":
        record["watermark_at_emission"] = 60
    elif case == "probabilities":
        record["probabilities"] = [0.1] * 4
    elif case == "label":
        record["label"] = 1
    with pytest.raises(ValueError):
        validator.accept(_events()[index], index, _reply(index, record))
    valid = [] if case == "early" else [_record("prediction")]
    validator.accept(_events()[index], index, _reply(index, *valid))


@pytest.mark.parametrize("case", ["missing", "wrong_counts", "extra_epoch", "after_finish"])
def test_terminal_evidence(case: str) -> None:
    """Require accurate final counts and a final lifecycle record.

    Args:
        case (str): Terminal response mutation.
    """
    validator = _started()
    validator.accept(_events()[1], 1, _reply(1))
    validator.accept(_events()[2], 2, _reply(2, _record("prediction")))
    record = _record("session_finished")
    records = [record]
    if case == "missing":
        records = []
    elif case == "wrong_counts":
        record.update(predicted_epochs=0, skipped_epochs=1)
    elif case == "extra_epoch":
        record.update(emitted_epochs=2, predicted_epochs=2)
    else:
        records.append(_record("prediction"))
    with pytest.raises(ValueError):
        validator.accept(_events()[3], 3, _reply(3, *records))
    with pytest.raises(ValueError):
        validator.finish()
    validator.accept(_events()[3], 3, _reply(3, _record("session_finished")))
    assert validator.finish()["predicted_epochs"] == 1


def test_skip_is_counted() -> None:
    """Include skipped epochs in the completed session count."""
    validator = _started()
    validator.accept(_events()[1], 1, _reply(1))
    validator.accept(_events()[2], 2, _reply(2, _record("skipped_epoch")))
    summary = _record("session_finished")
    summary.update(predicted_epochs=0, skipped_epochs=1)
    validator.accept(_events()[3], 3, _reply(3, summary))
    assert validator.finish()["skipped_epochs"] == 1


@pytest.mark.parametrize("case", ["missing_start", "duplicate_start", "premature_finish"])
def test_reply_lifecycle_order(case: str) -> None:
    """Reject absent, repeated, and premature lifecycle output.

    Args:
        case (str): Lifecycle violation to check.
    """
    if case == "missing_start":
        validator = SessionReplyValidator(_manifest(), _events())
        index, records = 0, []
    else:
        validator = _started()
        index = 1
        kind = "session_started" if case == "duplicate_start" else "session_finished"
        records = [_record(kind)]
    with pytest.raises(ValueError):
        validator.accept(_events()[index], index, _reply(index, *records))


def test_finish_flushes_complete_epochs_and_discards_partial_tail() -> None:
    """Allow the explicit finish boundary to complete epochs without prior watermarks."""
    events = [_events()[0], _event("finish", session_end_seconds=59.9)]
    validator = SessionReplyValidator(_manifest(), events)
    validator.accept(events[0], 0, _reply(0, _record("session_started")))
    records = validator.accept(events[1], 1, _reply(
        1, _record("prediction"), _record("session_finished"),
    ))
    assert len(records) == 2
    assert validator.finish()["emitted_epochs"] == 1


def test_empty_duration_session() -> None:
    """Allow a start and finish with no complete epoch."""
    events = [_events()[0], _event("finish", session_end_seconds=0)]
    validator = SessionReplyValidator(_manifest(), events)
    validator.accept(events[0], 0, _reply(0, _record("session_started")))
    summary = _record("session_finished")
    summary.update(emitted_epochs=0, predicted_epochs=0)
    validator.accept(events[1], 1, _reply(1, summary))
    assert validator.finish()["emitted_epochs"] == 0
    with pytest.raises(ValueError):
        validator.accept(events[1], 2, _reply(2))


def test_invalid_record_error_hides_values_and_exception_context() -> None:
    """Keep raw invalid response values outside public validation errors."""
    validator = SessionReplyValidator(_manifest(), _events())
    record = _record("session_started")
    record["secret-owner"] = "sensitive-payload"
    with pytest.raises(ValueError) as error:
        validator.accept(_events()[0], 0, _reply(0, record))
    assert "secret-owner" not in str(error.value)
    assert "sensitive-payload" not in str(error.value)
    assert error.value.__suppress_context__
