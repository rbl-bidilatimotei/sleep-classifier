import json
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from test_bundle_loader import _request
from test_bundle_loader import bundle_dir as bundle_dir
from test_bundle_loader import checkpoint as checkpoint

from sleep_classifier.bundle_loader import EvaluationBundle, inspect_bundle
from sleep_classifier.bundle_validation import validate_schema


def _manifest(path: Path) -> dict[str, Any]:
    """Read one temporary manifest without restoring model state.

    Args:
        path (Path): Synthetic bundle directory.
    """
    return json.loads((path / "manifest.json").read_text())


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Write one controlled manifest mutation for a contract test.

    Args:
        path (Path): Synthetic bundle directory.
        manifest (dict[str, Any]): Decoded manifest to serialize.
    """
    (path / "manifest.json").write_text(json.dumps(manifest))


@pytest.fixture
def cpu_bundle_dir(bundle_dir: Path) -> Path:
    """Add complete synthetic CPU parity evidence to the original fixed-model fixture.

    Args:
        bundle_dir (Path): Verified temporary checkpoint and documentation files.
    """
    manifest = _manifest(bundle_dir)
    manifest["schema_version"] = "1.1.0"
    manifest["runtime"]["validated_device"] = "cpu"
    manifest["backend_validation"] = {
        "reference_device": "mps", "candidate_device": "cpu", "absolute_tolerance": 2e-6,
        "validation_epochs": 2, "maximum_probability_difference": 1e-7,
        "prediction_disagreements": 0, "history_lengths_match": True,
        "reset_reasons_match": True, "weights_unchanged": True,
        "gradients_created": False, "training_performed": False,
        "test_observations_read": False, "source_predictions_sha256": "1" * 64,
        "reference_rows_sha256": "2" * 64,
        "checkpoint_sha256": manifest["files"]["checkpoint"]["sha256"],
        "platform": {"system": "synthetic", "machine": "cpu", "python": "3.11",
                     "torch": str(torch.__version__)},
    }
    _write_manifest(bundle_dir, manifest)
    return bundle_dir


def test_cpu_bundle_predicts_without_a_device_resolver_override(
    cpu_bundle_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use real CPU model operations without querying or falling back from a GPU.

    Args:
        cpu_bundle_dir (Path): Complete synthetic version-1.1 CPU bundle.
        monkeypatch (pytest.MonkeyPatch): Guards against accidental GPU availability queries.
    """
    mps = Mock(side_effect=AssertionError("MPS must not be queried"))
    cuda = Mock(side_effect=AssertionError("CUDA must not be queried"))
    monkeypatch.setattr(torch.backends.mps, "is_available", mps)
    monkeypatch.setattr(torch.cuda, "is_available", cuda)
    loaded = EvaluationBundle(cpu_bundle_dir)
    stream = loaded.predictor()
    before = stream.integrity()
    first = stream.predict(_request(0))
    second = stream.predict(_request(1))
    assert first["history_epochs"] == 1 and second["history_epochs"] == 2
    assert abs(sum(first["probabilities"]) - 1) < 1e-6
    assert all(parameter.device.type == "cpu" for parameter in stream._stream.model.parameters())
    assert stream.integrity() == before
    assert before["evaluation_mode"] and not before["gradients_created"]
    mps.assert_not_called()
    cuda.assert_not_called()


def test_explicit_device_must_match_cpu_contract(cpu_bundle_dir: Path) -> None:
    """Reject a request to execute a CPU-validated bundle through an unvalidated backend.

    Args:
        cpu_bundle_dir (Path): Complete synthetic CPU bundle.
    """
    loaded = EvaluationBundle(cpu_bundle_dir)
    with pytest.raises(ValueError, match="validated device"):
        loaded.predictor(device="mps")
    with pytest.raises(ValueError, match="validated device"):
        loaded.predictor(device="cuda")
    assert loaded.predictor(device="cpu").predict(_request(0))["history_epochs"] == 1


def test_v1_remains_mps_only(bundle_dir: Path) -> None:
    """Preserve the version-one backend contract instead of allowing a device-field edit.

    Args:
        bundle_dir (Path): Original synthetic MPS-profile manifest.
    """
    original = _manifest(bundle_dir)
    validate_schema(original, "manifest")
    original["runtime"]["validated_device"] = "cpu"
    _write_manifest(bundle_dir, original)
    with pytest.raises(ValueError, match="validated_device"):
        inspect_bundle(bundle_dir)


@pytest.mark.parametrize("field,value", [
    ("reference_device", "cpu"), ("candidate_device", "mps"),
    ("absolute_tolerance", 1e-4), ("validation_epochs", 0),
    ("maximum_probability_difference", 3e-6), ("prediction_disagreements", 1),
    ("history_lengths_match", False), ("reset_reasons_match", False),
    ("weights_unchanged", False), ("gradients_created", True),
    ("training_performed", True), ("test_observations_read", True),
    ("source_predictions_sha256", "invalid"), ("platform", {"system": "Linux"}),
])
def test_cpu_bundle_requires_accepted_complete_parity(
    cpu_bundle_dir: Path, field: str, value: Any,
) -> None:
    """Reject failed, incomplete, or weakened CPU acceptance evidence.

    Args:
        cpu_bundle_dir (Path): Complete synthetic CPU bundle.
        field (str): Parity field to change.
        value (Any): Invalid replacement value.
    """
    manifest = _manifest(cpu_bundle_dir)
    manifest["backend_validation"][field] = value
    _write_manifest(cpu_bundle_dir, manifest)
    with pytest.raises(ValueError, match="backend_validation"):
        inspect_bundle(cpu_bundle_dir)


def test_cpu_parity_digest_matches_before_checkpoint_loading(
    cpu_bundle_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind the validation record to the packaged checkpoint before deserialization.

    Args:
        cpu_bundle_dir (Path): Complete synthetic CPU bundle.
        monkeypatch (pytest.MonkeyPatch): Observer for checkpoint deserialization.
    """
    manifest = _manifest(cpu_bundle_dir)
    manifest["backend_validation"]["checkpoint_sha256"] = "0" * 64
    _write_manifest(cpu_bundle_dir, manifest)
    load = Mock(side_effect=AssertionError("Checkpoint must remain unread"))
    monkeypatch.setattr(torch, "load", load)
    with pytest.raises(ValueError, match="validation checkpoint digest"):
        EvaluationBundle(cpu_bundle_dir)
    load.assert_not_called()


@pytest.mark.parametrize("version", ["1.2.0", "2.0.0", None])
def test_manifest_dispatch_rejects_unsupported_versions(
    cpu_bundle_dir: Path, version: Any,
) -> None:
    """Require an explicit supported manifest version without changing epoch contracts.

    Args:
        cpu_bundle_dir (Path): Complete synthetic CPU bundle.
        version (Any): Unsupported or absent version value.
    """
    manifest = _manifest(cpu_bundle_dir)
    manifest["schema_version"] = version
    with pytest.raises(ValueError, match="schema_version"):
        validate_schema(manifest, "manifest")
    request = deepcopy(_request(0))
    request["schema_version"] = "1.1.0"
    with pytest.raises(ValueError):
        validate_schema(request, "epoch-request")


@pytest.mark.parametrize("change", ["missing_evidence", "mps_backend"])
def test_v1_1_requires_cpu_profile_and_backend_evidence(cpu_bundle_dir: Path, change: str) -> None:
    """Reject a minor-version change without the complete CPU profile.

    Args:
        cpu_bundle_dir (Path): Complete synthetic CPU bundle.
        change (str): Required profile element to remove or alter.
    """
    manifest = _manifest(cpu_bundle_dir)
    if change == "missing_evidence":
        manifest.pop("backend_validation")
    else:
        manifest["runtime"]["validated_device"] = "mps"
    _write_manifest(cpu_bundle_dir, manifest)
    with pytest.raises(ValueError, match="Invalid manifest"):
        inspect_bundle(cpu_bundle_dir)


def test_default_v1_predictor_preserves_mps_selection(
    bundle_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the original default backend without executing a GPU operation.

    Args:
        bundle_dir (Path): Original synthetic version-one MPS bundle.
        monkeypatch (pytest.MonkeyPatch): Observer replacing model construction only.
    """
    from sleep_classifier.streaming_inference import StreamingEpochPredictor

    loaded = EvaluationBundle(bundle_dir)
    constructor = Mock()
    monkeypatch.setattr(StreamingEpochPredictor, "from_checkpoint", constructor)
    loaded.predictor()
    assert constructor.call_args.kwargs["device"] == "mps"
