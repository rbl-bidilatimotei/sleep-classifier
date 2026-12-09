import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest
from test_bundle_loader import _request
from test_bundle_loader import bundle_dir as bundle_dir
from test_bundle_loader import checkpoint as checkpoint
from test_cpu_bundle_contract import cpu_bundle_dir as cpu_bundle_dir

from sleep_classifier import cpu_replay_probe
from sleep_classifier.bundle_loader import EvaluationBundle
from sleep_classifier.bundle_parity import EvaluationBundleParity
from sleep_classifier.bundle_validation import sha256_bytes
from sleep_classifier.cpu_replay_probe import CPUReplayProbe


@dataclass
class ReplayCase:
    """Keep the synthetic bundle and reference rows used by one probe test."""

    bundle_dir: Path
    replay_path: Path
    fold_dir: Path
    record: dict[str, Any]
    frame: pd.DataFrame
    saved: pd.DataFrame


@pytest.fixture
def replay_case(cpu_bundle_dir: Path, tmp_path: Path) -> ReplayCase:
    """Bind two genuine CPU predictions to a synthetic immutable replay document.

    Args:
        cpu_bundle_dir (Path): Complete random-weight CPU fixture bundle.
        tmp_path (Path): Isolated output and source-reference directory.
    """
    bundle = EvaluationBundle(cpu_bundle_dir)
    predictor = bundle.predictor()
    rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    saved_rows: list[dict[str, Any]] = []
    for index in range(2):
        request = _request(index)
        request["segment_id"] = 0
        request["time"] = float(request["time"])
        response = predictor.predict(request)
        rows.append({"request": request, "expected": response})
        frame_rows.append({key: request[key] for key in ("participant_id", "segment_id", "time")}
                          | request["features"])
        saved_rows.append({"participant_id": response["participant_id"], "time": response["time"],
                           "prediction": response["prediction"]}
                          | {f"probability_{stage}": value
                             for stage, value in enumerate(response["probabilities"])})
    frame = pd.DataFrame(frame_rows)
    saved = pd.DataFrame(saved_rows)
    fold = tmp_path / "fold"
    (fold / "results").mkdir(parents=True)
    source = fold / "results/validation_predictions.csv"
    saved.to_csv(source, index=False)
    source_digest = sha256_bytes(source.read_bytes())
    manifest_path = cpu_bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["backend_validation"]["reference_rows_sha256"] = (
        EvaluationBundleParity.reference_rows_digest(rows)
    )
    manifest["backend_validation"]["source_predictions_sha256"] = source_digest
    manifest_path.write_text(json.dumps(manifest))
    record = {"schema_version": "1.0.0",
              "bundle_manifest_sha256": sha256_bytes(manifest_path.read_bytes()),
              "reference_predictions_sha256": source_digest, "rows": rows}
    replay = tmp_path / "reference.json"
    replay.write_text(json.dumps(record))
    return ReplayCase(cpu_bundle_dir, replay, fold, record, frame, saved)


def test_cpu_probe_reproduces_all_bound_reference_rows(replay_case: ReplayCase) -> None:
    """Verify complete inference, identities, histories, resets, and frozen model state.

    Args:
        replay_case (ReplayCase): Complete synthetic CPU replay inputs.
    """
    report = CPUReplayProbe(replay_case.bundle_dir, replay_case.replay_path).run()
    assert report["status"] == "passed" and report["epochs"] == 2
    assert report["maximum_probability_difference"] == 0
    assert report["weights_unchanged"] and report["evaluation_mode"]
    assert report["history_lengths_match"] and report["reset_reasons_match"]
    assert not report["gradients_created"] and not report["gpu_used"]
    assert "rows" not in report and report["runtime"]["validated_device"] == "cpu"


@pytest.mark.parametrize("field,value", [
    ("schema_version", "2.0.0"), ("bundle_manifest_sha256", "0" * 64),
    ("reference_predictions_sha256", "0" * 64), ("extra", "unsupported"),
    ("rows", []),
])
def test_cpu_probe_rejects_wrong_or_incomplete_envelope(
    replay_case: ReplayCase, field: str, value: Any,
) -> None:
    """Reject unbound or incomplete inputs before constructing a predictor.

    Args:
        replay_case (ReplayCase): Complete synthetic CPU replay inputs.
        field (str): Envelope field to replace or add.
        value (Any): Invalid field value.
    """
    record = deepcopy(replay_case.record)
    record[field] = value
    replay_case.replay_path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        CPUReplayProbe(replay_case.bundle_dir, replay_case.replay_path).run()


@pytest.mark.parametrize("change", ["probability", "request", "order", "label", "history"])
def test_cpu_probe_rejects_reference_body_mutation(replay_case: ReplayCase, change: str) -> None:
    """Bind every row byte representation even when predictions would stay within tolerance.

    Args:
        replay_case (ReplayCase): Complete synthetic CPU replay inputs.
        change (str): Request or expected-response mutation.
    """
    record = deepcopy(replay_case.record)
    if change == "probability":
        record["rows"][0]["expected"]["probabilities"][0] += 1e-9
    elif change == "request":
        record["rows"][0]["request"]["features"]["heart_rate_mean"] += 1e-9
    elif change == "order":
        record["rows"].reverse()
    elif change == "label":
        record["rows"][0]["request"]["target"] = 0
    else:
        record["rows"][0]["expected"]["history_epochs"] = 2
    replay_case.replay_path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="canonical row digest"):
        CPUReplayProbe(replay_case.bundle_dir, replay_case.replay_path).run()


def test_cpu_probe_bounds_file_before_json_decode(
    replay_case: ReplayCase, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject oversized input before allocating or decoding an unbounded document.

    Args:
        replay_case (ReplayCase): Complete synthetic CPU replay inputs.
        monkeypatch (pytest.MonkeyPatch): Scoped small limit for the fixture.
    """
    monkeypatch.setattr(cpu_replay_probe, "_MAX_REPLAY_BYTES", 16)
    with pytest.raises(ValueError, match="input limit"):
        CPUReplayProbe(replay_case.bundle_dir, replay_case.replay_path).run()


def test_cpu_probe_rejects_mps_bundle_before_model_restoration(
    replay_case: ReplayCase, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject the original MPS profile without loading or querying a GPU.

    Args:
        replay_case (ReplayCase): Complete synthetic CPU replay inputs.
        monkeypatch (pytest.MonkeyPatch): Observer replacing checkpoint restoration.
    """
    path = replay_case.bundle_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["schema_version"] = "1.0.0"
    manifest["runtime"]["validated_device"] = "mps"
    manifest.pop("backend_validation")
    path.write_text(json.dumps(manifest))
    loader = Mock(side_effect=AssertionError("Model must remain unrestored"))
    monkeypatch.setattr(cpu_replay_probe, "EvaluationBundle", loader)
    with pytest.raises(ValueError, match="CPU-validated bundle"):
        CPUReplayProbe(replay_case.bundle_dir, replay_case.replay_path).run()
    loader.assert_not_called()


def test_create_replay_preserves_inputs_and_rejects_overwrite(
    replay_case: ReplayCase, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Create a complete portable request file without changing source or prior outputs.

    Args:
        replay_case (ReplayCase): Complete synthetic CPU replay inputs.
        monkeypatch (pytest.MonkeyPatch): Scoped prepared-input loader substitution.
        tmp_path (Path): Fresh destination directory.
    """
    digest = replay_case.record["reference_predictions_sha256"]
    loader = Mock(return_value=(replay_case.frame, replay_case.saved, digest))
    monkeypatch.setattr(EvaluationBundleParity, "reference_inputs", loader)
    output = tmp_path / "portable.json"
    CPUReplayProbe.create_replay(replay_case.bundle_dir, replay_case.fold_dir, output)
    assert json.loads(output.read_text()) == replay_case.record
    assert CPUReplayProbe(replay_case.bundle_dir, output).run()["status"] == "passed"
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        CPUReplayProbe.create_replay(replay_case.bundle_dir, replay_case.fold_dir, output)
    assert output.read_bytes() == original


@pytest.mark.parametrize("target", ["bundle", "fold"])
def test_create_replay_rejects_protected_destinations(
    replay_case: ReplayCase, target: str,
) -> None:
    """Keep portable outputs outside immutable model and measured source trees.

    Args:
        replay_case (ReplayCase): Complete synthetic CPU replay inputs.
        target (str): Protected tree to target.
    """
    directory = replay_case.bundle_dir if target == "bundle" else replay_case.fold_dir
    with pytest.raises(ValueError, match="outside bundle"):
        CPUReplayProbe.create_replay(replay_case.bundle_dir, replay_case.fold_dir,
                                     directory / "unexpected.json")
    assert not (directory / "unexpected.json").exists()


@pytest.mark.parametrize("change", [
    "probabilities", "prediction", "history_epochs", "reset_reason",
])
def test_cpu_probe_rejects_changed_runtime_responses(
    replay_case: ReplayCase, monkeypatch: pytest.MonkeyPatch, change: str,
) -> None:
    """Fail the real replay gate when the runtime differs from the bound reference.

    Args:
        replay_case (ReplayCase): Complete immutable reference inputs.
        monkeypatch (pytest.MonkeyPatch): Scoped output perturbation after model restoration.
        change (str): Runtime response field to perturb.
    """
    response = deepcopy(replay_case.record["rows"][0]["expected"])
    if change == "probabilities":
        response["probabilities"][0] += 1e-4
    elif change == "prediction":
        response["prediction"] = (response["prediction"] + 1) % 4
    elif change == "history_epochs":
        response["history_epochs"] = 2
    else:
        response["reset_reason"] = "time_gap"
    monkeypatch.setattr(cpu_replay_probe.BundlePredictor, "predict", Mock(return_value=response))
    with pytest.raises(ValueError, match="parity failed"):
        CPUReplayProbe(replay_case.bundle_dir, replay_case.replay_path).run()


def test_reference_rows_remain_label_free_after_hash_validation() -> None:
    """Keep the epoch-schema guard independent of the replay identity digest."""
    request = _request(0)
    request["target"] = 0
    with pytest.raises(ValueError, match="invalid request"):
        CPUReplayProbe._validate_row({"request": request, "expected": {}})


def test_cpu_probe_rejects_bundle_replacement_before_predictor_creation(
    replay_case: ReplayCase, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare the restored bundle with the preflight snapshot before running inference.

    Args:
        replay_case (ReplayCase): Complete immutable reference inputs.
        monkeypatch (pytest.MonkeyPatch): Scoped restored-manifest replacement.
    """
    manifest = json.loads((replay_case.bundle_dir / "manifest.json").read_text())
    manifest["bundle_id"] = "different-restored-bundle"
    restored = Mock(manifest=manifest)
    monkeypatch.setattr(cpu_replay_probe, "EvaluationBundle", Mock(return_value=restored))
    with pytest.raises(ValueError, match="between inspection and restoration"):
        CPUReplayProbe(replay_case.bundle_dir, replay_case.replay_path).run()
    restored.predictor.assert_not_called()


def test_cpu_probe_rejects_bundle_changes_after_replay(
    replay_case: ReplayCase, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a final bundle snapshot that no longer identifies the replayed artifact.

    Args:
        replay_case (ReplayCase): Complete immutable reference inputs.
        monkeypatch (pytest.MonkeyPatch): Scoped final-inspection replacement.
    """
    original = cpu_replay_probe.inspect_bundle(replay_case.bundle_dir)
    changed = deepcopy(original)
    changed["bundle_id"] = "changed-after-replay"
    inspect = Mock(side_effect=[original, changed])
    monkeypatch.setattr(cpu_replay_probe, "inspect_bundle", inspect)
    with pytest.raises(ValueError, match="changed during replay"):
        CPUReplayProbe(replay_case.bundle_dir, replay_case.replay_path).run()
    assert inspect.call_count == 2
