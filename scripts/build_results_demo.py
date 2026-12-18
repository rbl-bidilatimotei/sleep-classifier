import argparse
import json
from html import escape
from pathlib import Path
from string import Template
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "docs/demo/index.html"
EXPERIMENTS = ROOT / "docs/experiments"
STAGES = ("wake", "light", "deep", "REM")


def _read(directory: str) -> dict[str, Any]:
    """Read one curated aggregate report from the tracked evidence.

    Args:
        directory (str): Fixed name of an experiment directory.
    """
    return json.loads((EXPERIMENTS / directory / "report.json").read_bytes())


def _percent(value: float) -> str:
    """Format a proportion for the reviewer page.

    Args:
        value (float): Metric computed from saved development predictions.
    """
    return f"{value:.2%}"


def _stage_cards(errors: dict[str, Any], weighting: str) -> str:
    """Render the full prediction distributions for true Deep and true REM.

    Args:
        errors (dict[str, Any]): Archived target-specific counts and prediction shares.
        weighting (str): Field for the pooled or equal-participant share.
    """
    cards = []
    for target in ("deep", "REM"):
        stage = errors[target]
        label = "REM" if target == "REM" else "Deep"
        rows = []
        for name in STAGES:
            display = "REM" if name == "REM" else name.title()
            value = float(stage[weighting][name])
            rows.append(
                f'<li><span>{display}</span><meter min="0" max="1" value="{value:.8f}" '
                f'aria-label="True {label} predicted as {display}"></meter>'
                f"<strong>{_percent(value)}</strong></li>"
            )
        epochs = int(stage["target_epochs"])
        people = int(stage["participants_with_targets"])
        cards.append(
            f'<article class="stage"><h3>True {label}</h3>'
            f'<p class="note">{epochs:,} targets from {people} participants</p>'
            f'<ul class="distribution">{"".join(rows)}</ul></article>'
        )
    return "".join(cards)


def _recovery_rows(recovery: dict[str, Any]) -> str:
    """Render request counts from the successful frozen CPU service audit.

    Args:
        recovery (dict[str, Any]): Archived recovery report containing both cases.
    """
    if recovery["status"] != "passed" or recovery["records_match"] is not True:
        raise ValueError("The CPU recovery example requires matching accepted records")
    rows = []
    for key, label in (("control", "Healthy control"), ("fault", "Accepted reply lost")):
        case = recovery[key]
        cells = "".join(
            f"<td>{int(case[name])}</td>"
            for name in (
                "accepted_events",
                "event_requests",
                "retries",
                "duplicate_records_released",
            )
        )
        rows.append(f'<tr><th scope="row">{escape(label)}</th>{cells}</tr>')
    return "".join(rows)


def render_demo() -> str:
    """Build the reviewer page from matched development and archived CPU evidence."""
    sensitivity = _read("development-participant-sensitivity")
    errors = _read("development-deep-rem-errors")
    keys = ("scope", "manifest_sha256", "prediction_sha256_by_fold", "participants", "epochs")
    if any(sensitivity[key] != errors[key] for key in keys):
        raise ValueError("The two development summaries refer to different prediction files")
    recovery = _read("cpu-recovery-operator-2026-12-16")
    ranges = sensitivity["leave_one_participant_out"]
    accuracy = ranges["accuracy"]
    f1 = ranges["macro_f1"]
    template = Template((ROOT / "scripts/templates/results_demo.html").read_text(encoding="utf-8"))
    return template.substitute(
        accuracy=_percent(sensitivity["pooled"]["accuracy"]),
        macro_f1=_percent(sensitivity["pooled"]["macro_f1"]),
        participants=f"{int(sensitivity['participants']):,}",
        epochs=f"{int(sensitivity['epochs']):,}",
        accuracy_range=f"{_percent(accuracy['min'])} to {_percent(accuracy['max'])}",
        f1_range=f"{_percent(f1['min'])} to {_percent(f1['max'])}",
        pooled=_stage_cards(errors["stage_errors"], "pooled_prediction_share"),
        equal=_stage_cards(errors["stage_errors"], "equal_participant_prediction_share"),
        cases=_recovery_rows(recovery),
    )


def main() -> None:
    """Refresh the checked-in demo or confirm it matches the tracked reports."""
    parser = argparse.ArgumentParser(description="Build the offline evaluation demo")
    parser.add_argument("--check", action="store_true", help="Fail if the checked-in page is stale")
    args = parser.parse_args()
    rendered = render_demo().encode("utf-8")
    if args.check:
        if not DEMO.is_file() or DEMO.read_bytes() != rendered:
            parser.exit(1, "The evaluation demo is stale. Run scripts/build_results_demo.py.\n")
        return
    DEMO.write_bytes(rendered)


if __name__ == "__main__":
    main()
