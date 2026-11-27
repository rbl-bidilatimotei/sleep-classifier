import json
import logging
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from sleep_classifier.bundle_loader import BundlePredictor, EvaluationBundle
from sleep_classifier.bundle_validation import sha256_bytes, validate_schema
from sleep_classifier.checkpoint_audit import CheckpointReplayAudit
from sleep_classifier.streaming_inference import StreamingEpochPredictor

LOGGER = logging.getLogger(__name__)


class EvaluationBundleParity:
    """Verify packaged predictions against every saved validation target before publication."""

    def __init__(self, fold_dir: Path, bundle: EvaluationBundle | None) -> None:
        """Bind original development inputs and an optional staged inference bundle.

        Args:
            fold_dir (Path): Selected fold with prepared validation summaries.
            bundle (EvaluationBundle | None): Verified staged bundle, absent for CPU pre-validation.
        """
        self.fold_dir = fold_dir
        self.bundle = bundle


    def build(self) -> dict[str, Any]:
        """Replay the complete selected validation fold on its explicitly validated backend."""
        if self.bundle is None:
            raise ValueError("Packaged parity requires a verified evaluation bundle")
        device = self.bundle.manifest["runtime"]["validated_device"]
        LOGGER.info("Packaged %s validation: %s", device, self.fold_dir.name)
        frame, saved, digest = self.reference_inputs(device)
        report = self._compare(frame, saved, self._predict(frame))
        self._verify_saved_digest(digest)
        if device == "cpu":
            rows = self.reference_rows(frame, saved, self.bundle.manifest["model"]["raw_features"])
            return report | {"source_predictions_sha256": digest,
                             "reference_rows_sha256": self.reference_rows_digest(rows)}
        return report


    @classmethod
    def validate_checkpoint(
        cls, fold_dir: Path, checkpoint: dict[str, Any], checkpoint_sha256: str,
    ) -> dict[str, Any]:
        """Validate fixed CPU weights against recorded MPS predictions without running MPS.

        Args:
            fold_dir (Path): Selected development fold with cached inputs and recorded predictions.
            checkpoint (dict[str, Any]): Sanitized CPU checkpoint with saved fitted transforms.
            checkpoint_sha256 (str): Digest of the exact serialized checkpoint candidate.
        """
        if any(not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
               for tensor in checkpoint["state_dict"].values()):
            raise ValueError("CPU validation requires CPU checkpoint tensors")
        LOGGER.info("Frozen CPU checkpoint validation: %s", fold_dir.name)
        study = cls(fold_dir, None)
        frame, saved, digest = study.reference_inputs("cpu")
        predictor = BundlePredictor(StreamingEpochPredictor.from_checkpoint(
            checkpoint, checkpoint_sha256, device="cpu",
        ))
        results = study._predict_with(predictor, frame, checkpoint["features"])
        report = study._compare(frame, saved, results)
        study._verify_saved_digest(digest)
        rows = cls.reference_rows(frame, saved, checkpoint["features"])
        return report | {"source_predictions_sha256": digest,
                         "reference_rows_sha256": cls.reference_rows_digest(rows)}


    def reference_inputs(self, device: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
        """Load cached fold inputs and one immutable snapshot of the reference probabilities.

        Args:
            device (str): Explicit backend used to restore the prepared-fold model.
        """
        _, _, frame = CheckpointReplayAudit(self.fold_dir, device)._load()
        raw = (self.fold_dir / "results/validation_predictions.csv").read_bytes()
        saved = pd.read_csv(BytesIO(raw), dtype={"participant_id": str})
        saved = saved.sort_values(["participant_id", "time"], kind="stable").reset_index(drop=True)
        keys = ["participant_id", "time", "target"]
        if (len(frame) == 0
                or not np.array_equal(frame[keys].to_numpy(), saved[keys].to_numpy())):
            raise ValueError("Export parity requires the original validation target identities")
        return frame, saved, sha256_bytes(raw)


    @staticmethod
    def reference_rows(
        frame: pd.DataFrame, saved: pd.DataFrame, columns: list[str],
    ) -> list[dict[str, Any]]:
        """Bind label-free epoch requests to recorded probabilities and chronological state.

        Args:
            frame (pd.DataFrame): Prepared validation summaries in original replay order.
            saved (pd.DataFrame): Recorded probabilities for the same participant and epochs.
            columns (list[str]): Validated checkpoint raw feature names.
        """
        keys = ["participant_id", "time"]
        if not np.array_equal(frame[keys].to_numpy(), saved[keys].to_numpy()):
            raise ValueError("Reference replay requires matching participant and epoch identities")
        lengths = np.minimum(frame.groupby(["participant_id", "segment_id"]).cumcount() + 1, 30)
        reasons = EvaluationBundleParity._reset_reasons(frame)
        rows: list[dict[str, Any]] = []
        for record, reference, length, reason in zip(
            frame.to_dict("records"), saved.to_dict("records"), lengths, reasons, strict=True,
        ):
            request = {"participant_id": str(record["participant_id"]),
                       "segment_id": int(record["segment_id"]), "time": float(record["time"]),
                       "features": {name: float(record[name]) for name in columns}}
            expected = {"participant_id": request["participant_id"], "time": request["time"],
                        "prediction": int(reference["prediction"]),
                        "probabilities": [float(reference[f"probability_{stage}"])
                                          for stage in range(4)],
                        "history_epochs": int(length), "reset_reason": reason}
            validate_schema(request, "epoch-request")
            validate_schema(expected, "epoch-response")
            rows.append({"request": request, "expected": expected})
        return rows


    @staticmethod
    def reference_rows_digest(rows: list[dict[str, Any]]) -> str:
        """Hash one canonical finite JSON representation of all label-free replay rows.

        Args:
            rows (list[dict[str, Any]]): Ordered request and recorded-response pairs.
        """
        return sha256_bytes(json.dumps(rows, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=True, allow_nan=False).encode("utf-8"))


    def _verify_saved_digest(self, digest: str) -> None:
        """Reject reference-file changes while a full-fold replay is in progress.

        Args:
            digest (str): SHA-256 of the reference bytes before inference.
        """
        current = sha256_bytes((self.fold_dir / "results/validation_predictions.csv").read_bytes())
        if current != digest:
            raise ValueError("Saved validation probabilities changed during bundle parity")


    def _compare(
        self, frame: pd.DataFrame, saved: pd.DataFrame, results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Apply the same fixed tolerance, class, history, and reset policy to each backend.

        Args:
            frame (pd.DataFrame): Ordered validation identities and sensor summaries.
            saved (pd.DataFrame): Recorded reference probabilities for the same identities.
            results (list[dict[str, Any]]): Frozen streaming responses in matching order.
        """
        expected = saved[[f"probability_{index}" for index in range(4)]].to_numpy()
        if (not np.isfinite(expected).all() or (expected < 0).any()
                or not np.allclose(expected.sum(1), 1, atol=1e-6, rtol=0)
                or not np.array_equal(expected.argmax(1), saved.prediction.to_numpy())):
            raise ValueError("Saved validation probabilities must be finite and consistent")
        probabilities = np.asarray([row["probabilities"] for row in results])
        if probabilities.shape != expected.shape:
            raise ValueError("Bundle parity requires one four-class result per validation epoch")
        difference = float(np.abs(probabilities - expected).max())
        disagreements = int((probabilities.argmax(1) != saved.prediction.to_numpy()).sum())
        lengths = np.minimum(frame.groupby(["participant_id", "segment_id"]).cumcount() + 1, 30)
        reasons = self._reset_reasons(frame)
        if (not np.isfinite(probabilities).all() or difference > 2e-6 or disagreements
                or [row["reset_reason"] for row in results] != reasons
                or not np.array_equal([row["history_epochs"] for row in results], lengths)):
            raise ValueError(f"Bundle parity failed: max_difference={difference}, "
                             f"class_disagreements={disagreements}")
        return {"status": "passed", "validation_epochs": len(frame),
                "maximum_probability_difference": difference, "prediction_disagreements": 0,
                "history_lengths_match": True, "reset_reasons_match": True,
                "history_start_epochs": int((lengths == 1).sum()),
                "full_context_epochs": int((lengths == 30).sum()),
                "weights_unchanged": True, "gradients_created": False,
                "training_performed": False, "test_observations_read": False}


    @staticmethod
    def _reset_reasons(frame: pd.DataFrame) -> list[str | None]:
        """Derive expected resets from chronological metadata without using target labels.

        Args:
            frame (pd.DataFrame): Eligible validation identities and original segment boundaries.
        """
        reasons: list[str | None] = []
        previous: tuple[str, int, float] | None = None
        for current in frame[["participant_id", "segment_id", "time"]].itertuples(
            index=False, name=None,
        ):
            reason = None
            if previous is not None:
                if current[0] != previous[0]:
                    reason = "participant_change"
                elif current[1] != previous[1]:
                    reason = "segment_change"
                elif not np.isclose(current[2] - previous[2], 30, atol=1e-8, rtol=0):
                    reason = "time_gap"
            reasons.append(reason)
            previous = current
        return reasons


    def _predict(self, frame: pd.DataFrame) -> list[dict[str, Any]]:
        """Supply completed epochs to the packaged runtime without source-model fallback.

        Args:
            frame (pd.DataFrame): Ordered eligible development validation summaries.
        """
        if self.bundle is None:
            raise ValueError("Packaged parity requires a verified evaluation bundle")
        manifest = self.bundle.manifest
        predictor = self.bundle.predictor(device=manifest["runtime"]["validated_device"])
        return self._predict_with(predictor, frame, manifest["model"]["raw_features"])


    def _predict_with(
        self, predictor: BundlePredictor, frame: pd.DataFrame, columns: list[str],
    ) -> list[dict[str, Any]]:
        """Replay with evaluation mode and unchanged weight, buffer, and gradient state.

        Args:
            predictor (BundlePredictor): CPU candidate or validated packaged predictor.
            frame (pd.DataFrame): Ordered eligible development inputs.
            columns (list[str]): Declared raw feature names in checkpoint order.
        """
        before = predictor.integrity()
        results: list[dict[str, Any]] = []
        for index, row in enumerate(frame.to_dict("records"), start=1):
            results.append(predictor.predict({
                "participant_id": str(row["participant_id"]), "segment_id": int(row["segment_id"]),
                "time": float(row["time"]),
                "features": {name: float(row[name]) for name in columns},
            }))
            if index % 1000 == 0:
                LOGGER.info("Frozen parity %s: %d/%d epochs",
                            self.fold_dir.name, index, len(frame))
        after = predictor.integrity()
        if before != after or not after["evaluation_mode"] or after["gradients_created"]:
            raise ValueError("Packaged replay changed model state or created gradients")
        return results
