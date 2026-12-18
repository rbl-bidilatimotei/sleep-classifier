import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

_STAGES = ("wake", "light", "deep", "REM")
_ROOT = Path(__file__).resolve().parents[2]


def _pinned_bytes(path: Path, expected_digest: str) -> bytes:
    """Read a bounded study file and verify it before interpreting its contents.

    Args:
        path (Path): Fixed source path under the selected study directory.
        expected_digest (str): SHA-256 recorded by the chronological audit.
    """
    if any(part.is_symlink() for part in (path, *path.parents)) or not path.is_file():
        raise ValueError(f"Invalid study artifact path: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(8_388_609)
    if len(data) > 8_388_608 or hashlib.sha256(data).hexdigest() != expected_digest:
        raise ValueError(f"Study checksum or size differs: {path.name}")
    return data


def _fold_counts(raw: bytes, held_out: set[str]) -> dict[str, Counter[tuple[int, int]]]:
    """Collect per-participant confusion counts from one pinned validation CSV.

    Args:
        raw (bytes): Verified prediction CSV from the selected development fold.
        held_out (set[str]): Participants assigned to validation for that fold.
    """
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    fields = rows.fieldnames or []
    if len(fields) != len(set(fields)) or not {"participant_id", "time", "target",
                                               "prediction"} <= set(fields):
        raise ValueError("Invalid saved prediction columns")

    counts = {participant: Counter() for participant in held_out}
    seen: set[tuple[str, float]] = set()
    for row in rows:
        participant = row["participant_id"]
        if participant not in held_out:
            raise ValueError("Saved prediction has a participant outside its validation fold")
        time = float(row["time"])
        key = (participant, time)
        if not math.isfinite(time) or key in seen:
            raise ValueError("Invalid or repeated prediction epoch")
        seen.add(key)
        target, prediction = int(row["target"]), int(row["prediction"])
        if target not in range(4) or prediction not in range(4):
            raise ValueError("Saved prediction contains an unknown sleep stage")
        counts[participant][target, prediction] += 1
    if not all(counts.values()):
        raise ValueError("A held-out participant has no saved predictions")
    return counts


def _metrics(matrix: Counter[tuple[int, int]]) -> dict[str, float]:
    """Compute pooled accuracy, macro-F1, and stage recall from confusion counts.

    Args:
        matrix (Counter[tuple[int, int]]): Counts indexed by target and predicted class.
    """
    true_positives = [matrix[i, i] for i in range(4)]
    support = [sum(matrix[i, j] for j in range(4)) for i in range(4)]
    predicted = [sum(matrix[j, i] for j in range(4)) for i in range(4)]
    if not all(support):
        raise ValueError("Participant omission leaves a sleep stage without targets")
    return {
        "accuracy": sum(true_positives) / sum(support),
        "macro_f1": sum(2 * tp / (actual + guess) for tp, actual, guess in
                        zip(true_positives, support, predicted, strict=True)) / 4,
        **{f"{stage.lower()}_recall": true_positives[i] / support[i]
           for i, stage in enumerate(_STAGES)},
    }


def summarize(counts: dict[str, Counter[tuple[int, int]]]) -> dict[str, Any]:
    """Report how pooled metrics vary when each person's saved rows are omitted.

    Args:
        counts (dict[str, Counter[tuple[int, int]]]): One confusion counter per participant.
    """
    if len(counts) < 2:
        raise ValueError("Participant sensitivity needs more than one participant")
    pooled: Counter[tuple[int, int]] = Counter()
    for matrix in counts.values():
        pooled.update(matrix)
    baseline = _metrics(pooled)
    omitted = [_metrics(pooled - matrix) for matrix in counts.values()]
    return {
        "participants": len(counts),
        "epochs": pooled.total(),
        "target_support": {stage: sum(pooled[i, j] for j in range(4))
                           for i, stage in enumerate(_STAGES)},
        "pooled": baseline,
        "leave_one_participant_out": {
            name: {"min": min(row[name] for row in omitted),
                   "max": max(row[name] for row in omitted)}
            for name in baseline
        },
    }


def _stage_errors(
    counts: dict[str, Counter[tuple[int, int]]], target: int,
) -> dict[str, Any]:
    """Compare epoch-weighted and participant-weighted predictions for a true stage.

    Args:
        counts (dict[str, Counter[tuple[int, int]]]): Saved confusion counts by participant.
        target (int): True stage code to condition on.
    """
    rows = [tuple(matrix[target, prediction] for prediction in range(len(_STAGES)))
            for matrix in counts.values()]
    supported = [row for row in rows if sum(row) > 0]
    if not supported:
        raise ValueError(f"No development targets for {_STAGES[target]}")
    totals = [sum(column) for column in zip(*supported, strict=True)]
    support = sum(totals)
    errors = support - totals[target]
    return {
        "target_epochs": support,
        "participants_with_targets": len(supported),
        "participants_without_targets": len(counts) - len(supported),
        "prediction_counts": dict(zip(_STAGES, totals, strict=True)),
        "pooled_prediction_share": {
            name: totals[index] / support for index, name in enumerate(_STAGES)
        },
        "equal_participant_prediction_share": {
            name: statistics.mean(row[index] / sum(row) for row in supported)
            for index, name in enumerate(_STAGES)
        },
        "incorrect_epochs": errors,
        "light_share_of_incorrect_epochs": totals[1] / errors if errors else None,
    }


def summarize_stage_errors(counts: dict[str, Counter[tuple[int, int]]]) -> dict[str, Any]:
    """Summarize where saved Deep and REM targets were classified.

    Args:
        counts (dict[str, Counter[tuple[int, int]]]): One confusion counter per participant.
    """
    return {
        "participants": len(counts),
        "epochs": sum(matrix.total() for matrix in counts.values()),
        "stage_errors": {name: _stage_errors(counts, _STAGES.index(name))
                         for name in ("deep", "REM")},
    }


def analyze(
    study: Path, reference: dict[str, Any], split: dict[str, Any], *, stage_errors: bool = False,
) -> dict[str, Any]:
    """Verify the archived fold pins and analyze only held-out development predictions.

    Args:
        study (Path): Original fixed-recipe grouped development output directory.
        reference (dict[str, Any]): Tracked chronological audit with verified prediction hashes.
        split (dict[str, Any]): Tracked participant assignments for the baseline split.
        stage_errors (bool): Summarize Deep and REM instead of participant omission.
    """
    if (reference["status"] != "passed" or reference["training_performed"] is not False
            or reference["test_observations_read"] is not False):
        raise ValueError("A passed development-only chronological audit is required")
    pins = reference["plan"]
    manifest = json.loads(_pinned_bytes(study / "manifest.json", pins["reference_manifest_sha256"]))
    plan = manifest["plan"]
    development = set(split["train"]) | set(split["validation"])
    reserved = set(split["test"])
    folds = plan["folds"]
    names = [fold["name"] for fold in folds]
    validation = [participant for fold in folds for participant in fold["validation"]]
    if (development & reserved or set(plan["development"]) != development
            or set(plan["reserved_test"]) != reserved
            or plan["independent_outer_test"] is not False
            or names != pins["folds"] or len(set(names)) != len(names)
            or set(validation) != development or len(validation) != len(development)):
        raise ValueError("Study does not match the reserved participant split")
    if any(not re.fullmatch(r"fold-[0-9]+", name) for name in names):
        raise ValueError("Unexpected validation fold path")

    counts: dict[str, Counter[tuple[int, int]]] = {}
    hashes = {}
    for fold in folds:
        name = fold["name"]
        filename = "validation_predictions.csv"
        digest = pins["sources"][name][filename]
        data = _pinned_bytes(study / name / "results" / filename, digest)
        counts.update(_fold_counts(data, set(fold["validation"])))
        hashes[name] = digest

    return {
        "schema_version": "1.0.0",
        "scope": "saved_grouped_development_predictions",
        "manifest_sha256": pins["reference_manifest_sha256"],
        "prediction_sha256_by_fold": hashes,
        **(summarize_stage_errors(counts) if stage_errors else summarize(counts)),
    }


def main() -> None:
    """Print participant omission sensitivity for the fixed development recipe."""
    parser = argparse.ArgumentParser(description="Check saved development prediction sensitivity")
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--stage-errors", action="store_true")
    args = parser.parse_args()
    archive = _ROOT / "docs/experiments/chronological-inference-2026-11-23/summary.json"
    reference = json.loads(archive.read_bytes())
    split = json.loads((_ROOT / "configs/splits/baseline.json").read_bytes())
    try:
        report = analyze(args.study.absolute(), reference, split, stage_errors=args.stage_errors)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Development sensitivity analysis failed: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
