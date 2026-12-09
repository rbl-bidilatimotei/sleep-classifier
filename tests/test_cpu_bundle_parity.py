from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch
from bundle_fixtures import make_checkpoint

from sleep_classifier import bundle_parity
from sleep_classifier.bundle_loader import BundlePredictor, EvaluationBundle
from sleep_classifier.bundle_parity import EvaluationBundleParity
from sleep_classifier.bundle_validation import sha256_bytes
from sleep_classifier.streaming_inference import StreamingEpochPredictor


class CpuParityFixture:
    """Hold random-weight validation inputs and their synthetic recorded probabilities."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Create a cached comparison fixture without research observations or GPU calls.

        Args:
            root (Path): Temporary synthetic fold directory.
            monkeypatch (pytest.MonkeyPatch): Scoped replay-input replacement.
        """
        self.root = root
        self.checkpoint = make_checkpoint()
        self.frame = pd.DataFrame([
            {"participant_id": participant, "segment_id": segment, "time": time, "target": index,
             **{name: 60.0 + index if name.startswith("heart_rate") else .1 + index / 10
                for name in self.checkpoint["features"]}}
            for index, (participant, segment, time) in enumerate([
                ("synthetic-a", 0, 0.0), ("synthetic-a", 0, 30.0),
                ("synthetic-a", 1, 60.0), ("synthetic-b", 0, 0.0),
            ])
        ])
        predictor = BundlePredictor(StreamingEpochPredictor.from_checkpoint(
            self.checkpoint, "a" * 64, device="cpu",
        ))
        self.responses = [predictor.predict({
            "participant_id": row["participant_id"], "segment_id": row["segment_id"],
            "time": row["time"],
            "features": {name: row[name] for name in self.checkpoint["features"]},
        }) for row in self.frame.to_dict("records")]
        self.saved = self.frame[["participant_id", "time", "target"]].copy()
        self.saved["prediction"] = [row["prediction"] for row in self.responses]
        for stage in range(4):
            self.saved[f"probability_{stage}"] = [
                row["probabilities"][stage] for row in self.responses
            ]
        self.path = root / "results/validation_predictions.csv"
        self.path.parent.mkdir()
        self.save()
        self.audit = Mock()
        self.audit._load.return_value = (None, None, self.frame)
        self.audit_factory = Mock(return_value=self.audit)
        monkeypatch.setattr(bundle_parity, "CheckpointReplayAudit", self.audit_factory)


    def save(self) -> None:
        """Write the current temporary reference table."""
        self.saved.to_csv(self.path, index=False)


@pytest.fixture
def cpu_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CpuParityFixture:
    """Provide synthetic cached references without GPU initialization.

    Args:
        tmp_path (Path): Temporary fold directory.
        monkeypatch (pytest.MonkeyPatch): Scoped source and device traps.
    """
    case = CpuParityFixture(tmp_path, monkeypatch)
    monkeypatch.setattr(torch.backends.mps, "is_available", Mock(side_effect=AssertionError("MPS")))
    monkeypatch.setattr(torch.cuda, "is_available", Mock(side_effect=AssertionError("CUDA")))
    return case


def test_cpu_validation_replays_recorded_probabilities_and_preserves_state(
    cpu_case: CpuParityFixture,
) -> None:
    """Match cached probabilities without invoking a GPU or changing synthetic weights.

    Args:
        cpu_case (CpuParityFixture): Synthetic fixed-checkpoint comparison.
    """
    before = {name: value.clone() for name, value in cpu_case.checkpoint["state_dict"].items()}
    result = EvaluationBundleParity.validate_checkpoint(cpu_case.root, cpu_case.checkpoint, "a"*64)
    assert result["status"] == "passed" and result["validation_epochs"] == 4
    assert result["maximum_probability_difference"] < 1e-14
    assert result["history_lengths_match"] and result["reset_reasons_match"]
    assert result["source_predictions_sha256"] == sha256_bytes(cpu_case.path.read_bytes())
    assert result["weights_unchanged"] and not result["gradients_created"]
    assert not result["training_performed"] and not result["test_observations_read"]
    cpu_case.audit_factory.assert_called_once_with(cpu_case.root, "cpu")
    assert all(torch.equal(before[name], value)
               for name, value in cpu_case.checkpoint["state_dict"].items())


@pytest.mark.parametrize("change", ["identity", "probability", "class", "nonfinite"])
def test_cpu_validation_rejects_changed_reference(cpu_case: CpuParityFixture, change: str) -> None:
    """Reject mismatched identities, numeric drift, inconsistent decisions, and nonfinite evidence.

    Args:
        cpu_case (CpuParityFixture): Synthetic fixed-checkpoint comparison.
        change (str): Reference corruption to simulate.
    """
    if change == "identity":
        cpu_case.saved.loc[0, "time"] = 1
    elif change == "probability":
        cpu_case.saved.loc[0, "probability_0"] += 1e-3
        cpu_case.saved.loc[0, "probability_1"] -= 1e-3
    elif change == "class":
        cpu_case.saved.loc[0, "prediction"] = (int(cpu_case.saved.loc[0, "prediction"]) + 1) % 4
    else:
        cpu_case.saved.loc[0, "probability_0"] = np.nan
    cpu_case.save()
    with pytest.raises(ValueError):
        EvaluationBundleParity.validate_checkpoint(cpu_case.root, cpu_case.checkpoint, "a"*64)


@pytest.mark.parametrize("field,value", [("history_epochs", 29), ("reset_reason", "time_gap")])
def test_cpu_validation_rejects_history_or_reset_drift(
    cpu_case: CpuParityFixture, monkeypatch: pytest.MonkeyPatch, field: str, value: object,
) -> None:
    """Preserve chronological state semantics when changing only the backend.

    Args:
        cpu_case (CpuParityFixture): Synthetic fixed-checkpoint comparison.
        monkeypatch (pytest.MonkeyPatch): Scoped synthetic response replacement.
        field (str): State field to corrupt.
        value (object): Incorrect state value.
    """
    responses = deepcopy(cpu_case.responses)
    responses[0][field] = value
    monkeypatch.setattr(EvaluationBundleParity, "_predict_with", Mock(return_value=responses))
    with pytest.raises(ValueError, match="Bundle parity failed"):
        EvaluationBundleParity.validate_checkpoint(cpu_case.root, cpu_case.checkpoint, "a"*64)


class ReferenceMutation:
    """Mutate temporary evidence during inference to test the replay identity guard."""

    def __init__(self, fixture: CpuParityFixture) -> None:
        """Bind a synthetic comparison table.

        Args:
            fixture (CpuParityFixture): Temporary probabilities and matching responses.
        """
        self.fixture = fixture


    def __call__(self, *args: Any) -> list[dict[str, Any]]:
        """Return matching outputs while changing the source bytes.

        Args:
            *args (Any): Ignored predictor, frame, and feature-column inputs.
        """
        self.fixture.path.write_bytes(self.fixture.path.read_bytes() + b"\n")
        return self.fixture.responses


def test_reference_change_during_cpu_replay_is_rejected(
    cpu_case: CpuParityFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind successful numeric parity to the same immutable reference snapshot.

    Args:
        cpu_case (CpuParityFixture): Synthetic fixed-checkpoint comparison.
        monkeypatch (pytest.MonkeyPatch): Scoped replay callback replacement.
    """
    monkeypatch.setattr(EvaluationBundleParity, "_predict_with", ReferenceMutation(cpu_case))
    with pytest.raises(ValueError, match="changed during"):
        EvaluationBundleParity.validate_checkpoint(cpu_case.root, cpu_case.checkpoint, "a"*64)


def test_predictor_integrity_changes_block_cpu_parity(cpu_case: CpuParityFixture) -> None:
    """Reject a predictor whose state or gradient report changes after replay.

    Args:
        cpu_case (CpuParityFixture): Synthetic fixed-checkpoint comparison.
    """
    predictor = Mock(spec=BundlePredictor)
    predictor.predict.side_effect = cpu_case.responses
    before = {"state_sha256": "1"*64, "evaluation_mode": True, "gradients_created": False}
    predictor.integrity.side_effect = [before, before | {"gradients_created": True}]
    with pytest.raises(ValueError, match="changed model state"):
        EvaluationBundleParity(cpu_case.root, None)._predict_with(
            predictor, cpu_case.frame, cpu_case.checkpoint["features"],
        )


def test_packaged_cpu_replay_selects_only_its_manifest_device(cpu_case: CpuParityFixture) -> None:
    """Use the bundle's approved backend instead of a hardcoded MPS default.

    Args:
        cpu_case (CpuParityFixture): Synthetic fixed-checkpoint comparison.
    """
    predictor = BundlePredictor(StreamingEpochPredictor.from_checkpoint(
        cpu_case.checkpoint, "a"*64, device="cpu",
    ))
    bundle = Mock(spec=EvaluationBundle)
    bundle.manifest = {"runtime": {"validated_device": "cpu"},
                       "model": {"raw_features": cpu_case.checkpoint["features"]}}
    bundle.predictor = Mock(return_value=predictor)
    result = EvaluationBundleParity(cpu_case.root, bundle).build()
    assert result["status"] == "passed"
    assert result["source_predictions_sha256"] == sha256_bytes(cpu_case.path.read_bytes())
    bundle.predictor.assert_called_once_with(device="cpu")



def test_reference_rows_bind_features_and_expected_state_without_targets(
    cpu_case: CpuParityFixture,
) -> None:
    """Bind the full replay payload while keeping stage targets out of exported requests.

    Args:
        cpu_case (CpuParityFixture): Synthetic prepared inputs and recorded probabilities.
    """
    frame, saved, _ = EvaluationBundleParity(cpu_case.root, None).reference_inputs("cpu")
    rows = EvaluationBundleParity.reference_rows(frame, saved, cpu_case.checkpoint["features"])
    assert all(set(row) == {"request", "expected"} for row in rows)
    assert all(set(row["request"]) == {"participant_id", "segment_id", "time", "features"}
               for row in rows)
    assert all("target" not in row["expected"] and "label" not in row["expected"] for row in rows)
    assert [row["expected"]["history_epochs"] for row in rows] == [1, 2, 1, 1]
    assert [row["expected"]["reset_reason"] for row in rows] == [
        None, None, "segment_change", "participant_change",
    ]
    digest = EvaluationBundleParity.reference_rows_digest(rows)
    altered = deepcopy(rows)
    altered[0]["request"]["features"]["heart_rate_mean"] += .5
    assert EvaluationBundleParity.reference_rows_digest(altered) != digest
    result = EvaluationBundleParity.validate_checkpoint(cpu_case.root, cpu_case.checkpoint, "a"*64)
    assert result["reference_rows_sha256"] == digest


def test_reference_rows_reject_target_columns(cpu_case: CpuParityFixture) -> None:
    """Prevent an incorrectly supplied feature list from exporting stage targets as inputs.

    Args:
        cpu_case (CpuParityFixture): Synthetic prepared inputs and recorded probabilities.
    """
    with pytest.raises(ValueError):
        EvaluationBundleParity.reference_rows(
            cpu_case.frame, cpu_case.saved, [*cpu_case.checkpoint["features"], "target"],
        )
