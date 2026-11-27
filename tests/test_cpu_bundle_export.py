import json
from typing import Any
from unittest.mock import Mock

import pytest
import yaml
from test_bundle_export import ExportFixture
from test_bundle_export import export_case as export_case

from sleep_classifier.bundle_export import BundleExportConfig, EvaluationBundleExporter
from sleep_classifier.bundle_loader import EvaluationBundle
from sleep_classifier.bundle_parity import EvaluationBundleParity
from sleep_classifier.bundle_validation import sha256_bytes


def cpu_case(
    case: ExportFixture, monkeypatch: pytest.MonkeyPatch,
) -> tuple[EvaluationBundleExporter, Mock]:
    """Select CPU and isolate numerical validation from a synthetic immutable source.

    Args:
        case (ExportFixture): Synthetic source checkpoint and original audit evidence.
        monkeypatch (pytest.MonkeyPatch): Scoped parity-method substitutions.
    """
    path = case.exporter.config_path
    settings = yaml.safe_load(path.read_text())
    settings["device"] = "cpu"
    settings["bundle_id"] = "synthetic-cpu-v1"
    path.write_text(yaml.safe_dump(settings))
    prediction_path = case.source_path.parent / "validation_predictions.csv"
    prediction_path.write_text("synthetic recorded MPS probabilities")
    digest = sha256_bytes(prediction_path.read_bytes())
    fold = settings["fold"]
    case.report["plan"]["sources"][fold]["validation_predictions.csv"] = digest
    report = {"status": "passed", "validation_epochs": 2,
              "maximum_probability_difference": 1e-7, "prediction_disagreements": 0,
              "history_lengths_match": True, "reset_reasons_match": True,
              "weights_unchanged": True, "gradients_created": False,
              "training_performed": False, "test_observations_read": False,
              "source_predictions_sha256": digest, "reference_rows_sha256": "a"*64}
    prepass = Mock(return_value=report)
    monkeypatch.setattr(EvaluationBundleParity, "validate_checkpoint", prepass)
    case.parity.return_value = report.copy()
    return EvaluationBundleExporter(path), prepass


def test_cpu_export_attaches_measured_proof_before_publication(
    export_case: ExportFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain fixed tensor bytes and publish only a fully compared CPU profile.

    Args:
        export_case (ExportFixture): Synthetic source and isolated exporter dependencies.
        monkeypatch (pytest.MonkeyPatch): Scoped parity-method substitutions.
    """
    original = export_case.source_path.read_bytes()
    exporter, prepass = cpu_case(export_case, monkeypatch)
    output = exporter.export()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["schema_version"] == "1.1.0"
    assert manifest["runtime"]["validated_device"] == "cpu"
    assert manifest["backend_validation"]["checkpoint_sha256"] == sha256_bytes(
        (output / "checkpoint.pt").read_bytes(),
    )
    assert manifest["backend_validation"]["reference_device"] == "mps"
    assert manifest["backend_validation"]["reference_rows_sha256"] == "a"*64
    assert export_case.source_path.read_bytes() == original
    assert prepass.call_args.args[0] == exporter.source.fold_dir
    assert prepass.call_args.args[2] == manifest["files"]["checkpoint"]["sha256"]
    assert EvaluationBundle(output).manifest == manifest
    prepass.reset_mock()
    exporter.read_existing()
    prepass.assert_not_called()


@pytest.mark.parametrize("field,value", [
    ("maximum_probability_difference", 3e-6), ("prediction_disagreements", 1),
    ("weights_unchanged", False), ("gradients_created", True),
    ("test_observations_read", True), ("source_predictions_sha256", "b"*64),
])
def test_cpu_export_rejects_failed_prepass_without_publishing(
    export_case: ExportFixture, monkeypatch: pytest.MonkeyPatch, field: str, value: Any,
) -> None:
    """Reject incomplete or failed backend evidence before an immutable bundle appears.

    Args:
        export_case (ExportFixture): Synthetic source and isolated exporter dependencies.
        monkeypatch (pytest.MonkeyPatch): Scoped parity-method substitutions.
        field (str): Measured condition to invalidate.
        value (Any): Rejected evidence value.
    """
    exporter, prepass = cpu_case(export_case, monkeypatch)
    prepass.return_value[field] = value
    with pytest.raises(ValueError):
        exporter.export()
    assert not exporter.output_dir.exists()
    assert not exporter.verification_path.exists()


@pytest.mark.parametrize("field", [
    "validation_epochs", "weights_unchanged", "reference_rows_sha256",
])
def test_packaged_cpu_replay_must_reproduce_prepass(
    export_case: ExportFixture, monkeypatch: pytest.MonkeyPatch, field: str,
) -> None:
    """Refuse publication when restored-model evidence differs or drops required fields.

    Args:
        export_case (ExportFixture): Synthetic source and isolated exporter dependencies.
        monkeypatch (pytest.MonkeyPatch): Scoped parity-method substitutions.
        field (str): Evidence key removed from the packaged comparison.
    """
    exporter, _ = cpu_case(export_case, monkeypatch)
    del export_case.parity.return_value[field]
    with pytest.raises(ValueError, match="Packaged CPU parity changed"):
        exporter.export()
    assert not exporter.output_dir.exists()


@pytest.mark.parametrize("device", ["cuda", "auto", True, None])
def test_export_backend_is_explicit_cpu_or_mps(
    export_case: ExportFixture, device: Any,
) -> None:
    """Reject automatic fallback and unsupported export devices before source restoration.

    Args:
        export_case (ExportFixture): Synthetic export settings.
        device (Any): Unsupported backend declaration.
    """
    path = export_case.exporter.config_path
    settings = yaml.safe_load(path.read_text())
    settings["device"] = device
    path.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError):
        BundleExportConfig.load(path)
