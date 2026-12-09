import argparse
import json
import logging
import platform
import sys
from pathlib import Path
from typing import Any

import torch

from sleep_classifier.bundle_loader import BundlePredictor, EvaluationBundle, inspect_bundle
from sleep_classifier.bundle_parity import EvaluationBundleParity
from sleep_classifier.bundle_validation import sha256_bytes, strict_json_loads, validate_schema

LOGGER = logging.getLogger(__name__)
_MAX_REPLAY_BYTES = 64 * 1024 * 1024
_MAX_REPLAY_ROWS = 100_000
_REPLAY_FIELDS = {
    "schema_version", "bundle_manifest_sha256", "reference_predictions_sha256", "rows",
}


class CPUReplayProbe:
    """Compare a copied CPU bundle with bounded, label-free recorded replay expectations."""

    def __init__(self, bundle_dir: Path, replay_path: Path) -> None:
        """Retain explicit bundle and prepared-replay locations.

        Args:
            bundle_dir (Path): Complete version-1.1 CPU evaluation bundle.
            replay_path (Path): Bounded JSON document containing requests and expected responses.
        """
        self.bundle_dir = bundle_dir
        self.replay_path = replay_path


    def _read_replay(self) -> tuple[dict[str, Any], str]:
        """Read at most the configured byte limit before decoding strict JSON."""
        with self.replay_path.open("rb") as stream:
            data = stream.read(_MAX_REPLAY_BYTES + 1)
        if len(data) > _MAX_REPLAY_BYTES:
            raise ValueError("CPU replay exceeds the 64 MiB input limit")
        try:
            record = strict_json_loads(data)
        except (ValueError, RecursionError) as error:
            raise ValueError("CPU replay must contain bounded strict JSON") from error
        if type(record) is not dict or record.keys() != _REPLAY_FIELDS:
            raise ValueError("CPU replay must contain exactly the documented fields")
        if record["schema_version"] != "1.0.0":
            raise ValueError("Unsupported CPU replay schema version")
        return record, sha256_bytes(data)


    def _validate_replay(self, replay: dict[str, Any], manifest: dict[str, Any]) -> None:
        """Bind complete replay rows to the selected bundle and saved prediction identity.

        Args:
            replay (dict[str, Any]): Strictly decoded replay document.
            manifest (dict[str, Any]): Hash-verified CPU bundle manifest.
        """
        digest = sha256_bytes((self.bundle_dir / "manifest.json").read_bytes())
        if replay["bundle_manifest_sha256"] != digest:
            raise ValueError("CPU replay manifest digest differs from the selected bundle")
        validation = manifest["backend_validation"]
        if replay["reference_predictions_sha256"] != validation["source_predictions_sha256"]:
            raise ValueError("CPU replay reference prediction digest differs from the CPU evidence")
        rows = replay["rows"]
        if (type(rows) is not list or not 0 < len(rows) <= _MAX_REPLAY_ROWS
                or len(rows) != validation["validation_epochs"]):
            raise ValueError("CPU replay must cover the complete validated epoch count")
        digest = EvaluationBundleParity.reference_rows_digest(rows)
        if digest != validation["reference_rows_sha256"]:
            raise ValueError("CPU replay canonical row digest differs from the validation evidence")
        for row in rows:
            self._validate_row(row)


    @staticmethod
    def _validate_row(row: Any) -> None:
        """Reject labels, extra fields, invalid probabilities, and mismatched epoch identities.

        Args:
            row (Any): One candidate request/response pair from the replay file.
        """
        if type(row) is not dict or row.keys() != {"request", "expected"}:
            raise ValueError("CPU replay rows require exactly request and expected fields")
        try:
            validate_schema(row["request"], "epoch-request")
            BundlePredictor._validate_response(row["expected"], row["request"])
        except (ValueError, RecursionError):
            raise ValueError("CPU replay contains an invalid request or response") from None


    @staticmethod
    def _compare_response(actual: dict[str, Any], expected: dict[str, Any]) -> float:
        """Require accepted probability, class, history, and reset parity for one epoch.

        Args:
            actual (dict[str, Any]): CPU bundle response.
            expected (dict[str, Any]): Validated saved reference response.
        """
        difference = max(abs(left - right) for left, right in zip(
            actual["probabilities"], expected["probabilities"], strict=True,
        ))
        if (difference > 2e-6 or actual["prediction"] != expected["prediction"]
                or actual["history_epochs"] != expected["history_epochs"]
                or actual["reset_reason"] != expected["reset_reason"]):
            raise ValueError("CPU replay prediction, probability, history, or reset parity failed")
        return difference


    @staticmethod
    def create_replay(bundle_dir: Path, fold_dir: Path, output: Path) -> Path:
        """Write immutable, label-free reference rows for a later isolated CPU probe.

        Args:
            bundle_dir (Path): Validated CPU bundle tied to the current runtime.
            fold_dir (Path): Original development fold used to validate that bundle.
            output (Path): Fresh JSON destination outside bundle and measured fold trees.
        """
        destination = output.resolve()
        if any(destination.is_relative_to(path.resolve()) for path in (bundle_dir, fold_dir)):
            raise ValueError("CPU replay output must stay outside bundle and measured fold trees")
        bundle = EvaluationBundle(bundle_dir)
        manifest = bundle.manifest
        if (manifest["schema_version"] != "1.1.0"
                or manifest["runtime"]["validated_device"] != "cpu"):
            raise ValueError("CPU replay creation requires a CPU-validated bundle")
        parity = EvaluationBundleParity(fold_dir, bundle)
        frame, saved, saved_digest = parity.reference_inputs("cpu")
        rows = parity.reference_rows(frame, saved, manifest["model"]["raw_features"])
        replay = {
            "schema_version": "1.0.0",
            "bundle_manifest_sha256": sha256_bytes((bundle_dir / "manifest.json").read_bytes()),
            "reference_predictions_sha256": saved_digest,
            "rows": rows,
        }
        probe = CPUReplayProbe(bundle_dir, output)
        probe._validate_replay(replay, manifest)
        if inspect_bundle(bundle_dir) != manifest:
            raise ValueError("CPU bundle changed while preparing the replay")
        source = fold_dir / "results/validation_predictions.csv"
        if sha256_bytes(source.read_bytes()) != saved_digest:
            raise ValueError("Reference predictions changed while preparing the replay")
        payload = (json.dumps(replay, indent=2, allow_nan=False) + "\n").encode("utf-8")
        if len(payload) > _MAX_REPLAY_BYTES:
            raise ValueError("CPU replay exceeds the 64 MiB input limit")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            stream.write(payload)
        return output


    def run(self) -> dict[str, Any]:
        """Replay all validated epochs without source artifacts, fitting, or GPU execution."""
        manifest = inspect_bundle(self.bundle_dir)
        if (manifest["schema_version"] != "1.1.0"
                or manifest["runtime"]["validated_device"] != "cpu"):
            raise ValueError("CPU replay requires a version-1.1 CPU-validated bundle")
        replay, replay_digest = self._read_replay()
        self._validate_replay(replay, manifest)
        bundle = EvaluationBundle(self.bundle_dir)
        if bundle.manifest != manifest:
            raise ValueError("CPU bundle changed between inspection and restoration")
        predictor = bundle.predictor()
        before = predictor.integrity()
        maximum = 0.0
        for index, row in enumerate(replay["rows"], start=1):
            actual = predictor.predict(row["request"])
            maximum = max(maximum, self._compare_response(actual, row["expected"]))
            if index % 1000 == 0:
                LOGGER.info("CPU replay probe: %d/%d epochs", index, len(replay["rows"]))
        after = predictor.integrity()
        if (inspect_bundle(self.bundle_dir) != manifest
                or sha256_bytes((self.bundle_dir / "manifest.json").read_bytes())
                != replay["bundle_manifest_sha256"]):
            raise ValueError("CPU bundle changed during replay")
        if before != after or not after["evaluation_mode"] or after["gradients_created"]:
            raise ValueError("CPU replay changed model state or created gradients")
        return self._report(replay, replay_digest, manifest, maximum)


    @staticmethod
    def _report(
        replay: dict[str, Any], replay_digest: str, manifest: dict[str, Any], maximum: float,
    ) -> dict[str, Any]:
        """Describe measured parity without exposing sensor observations or expected rows.

        Args:
            replay (dict[str, Any]): Complete verified replay document.
            replay_digest (str): SHA-256 of the original replay bytes.
            manifest (dict[str, Any]): CPU bundle manifest tied to the current runtime.
            maximum (float): Largest absolute probability difference across all epochs.
        """
        return {
            "status": "passed", "epochs": len(replay["rows"]),
            "maximum_probability_difference": maximum, "prediction_disagreements": 0,
            "history_lengths_match": True, "reset_reasons_match": True,
            "weights_unchanged": True, "evaluation_mode": True, "gradients_created": False,
            "platform": {"system": platform.system(), "machine": platform.machine(),
                         "python": platform.python_version(), "torch": str(torch.__version__)},
            "runtime": manifest["runtime"], "replay_sha256": replay_digest,
            "bundle_manifest_sha256": replay["bundle_manifest_sha256"],
            "reference_predictions_sha256": replay["reference_predictions_sha256"],
            "reference_rows_sha256": manifest["backend_validation"]["reference_rows_sha256"],
            "training_performed": False, "test_observations_read": False, "gpu_used": False,
        }


def main() -> None:
    """Run a bounded CPU parity probe against copied bundle and replay inputs."""
    parser = argparse.ArgumentParser(description="Verify full saved-reference CPU bundle parity")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    report = CPUReplayProbe(args.bundle, args.replay).run()
    sys.stdout.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
