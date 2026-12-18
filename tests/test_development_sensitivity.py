import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from sleep_classifier.development_sensitivity import analyze


@pytest.fixture
def study(tmp_path: Path) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Build two development folds with known predictions and a separate reserved roster.

    Args:
        tmp_path (Path): Temporary study location without any source observations.
    """
    split = {"train": ["a"], "validation": ["b"], "test": ["reserved"]}
    folds = [
        {"name": "fold-01", "validation": ["a"]},
        {"name": "fold-02", "validation": ["b"]},
    ]
    manifest = json.dumps({
        "plan": {"development": ["a", "b"], "reserved_test": ["reserved"],
                 "independent_outer_test": False, "folds": folds},
    }).encode()
    (tmp_path / "manifest.json").write_bytes(manifest)
    sources = {}
    for fold, participant, offset in (("fold-01", "a", 0), ("fold-02", "b", 1)):
        path = tmp_path / fold / "results" / "validation_predictions.csv"
        path.parent.mkdir(parents=True)
        csv = "participant_id,time,target,prediction\n" + "".join(
            f"{participant},{stage * 30},{stage},{(stage + offset) % 4}\n"
            for stage in range(4)
        )
        path.write_text(csv)
        sources[fold] = {path.name: hashlib.sha256(csv.encode()).hexdigest()}
    reference = {
        "status": "passed", "training_performed": False, "test_observations_read": False,
        "plan": {"reference_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                 "folds": [fold["name"] for fold in folds], "sources": sources},
    }
    return tmp_path, reference, split


def test_omission_uses_all_epochs_of_one_participant(
    study: tuple[Path, dict[str, Any], dict[str, Any]],
) -> None:
    """Check pooled scores and both omission endpoints from known confusion tables.

    Args:
        study (tuple[Path, dict[str, Any], dict[str, Any]]): Pinned synthetic study inputs.
    """
    result = analyze(*study)
    assert result["epochs"] == 8 and result["participants"] == 2
    for name in ("accuracy", "macro_f1", "rem_recall", "deep_recall"):
        assert result["pooled"][name] == 0.5
        assert result["leave_one_participant_out"][name] == {"min": 0.0, "max": 1.0}


@pytest.mark.parametrize("change", ["csv_bytes", "foreign_participant", "reserved_roster"])
def test_analysis_rejects_source_or_split_mismatch(
    study: tuple[Path, dict[str, Any], dict[str, Any]], change: str,
) -> None:
    """Reject altered predictions and participants outside the pinned development folds.

    Args:
        study (tuple[Path, dict[str, Any], dict[str, Any]]): Pinned synthetic study inputs.
        change (str): Source or roster corruption to exercise.
    """
    root, reference, split = study
    prediction = root / "fold-01/results/validation_predictions.csv"
    if change == "reserved_roster":
        split["test"].append("a")
        prediction.unlink()
    else:
        text = prediction.read_text().replace("a,", "reserved,")
        prediction.write_text(text)
        if change == "foreign_participant":
            reference["plan"]["sources"]["fold-01"][prediction.name] = hashlib.sha256(
                text.encode(),
            ).hexdigest()
    message = {"csv_bytes": "checksum", "foreign_participant": "outside",
               "reserved_roster": "reserved participant split"}[change]
    with pytest.raises(ValueError, match=message):
        analyze(*study)
