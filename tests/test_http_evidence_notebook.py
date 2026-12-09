import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from IPython.core.inputtransformer2 import TransformerManager
from test_http_replay_evidence import evidence_config as evidence_config

from sleep_classifier.http_replay import HTTPReplayConfig, HTTPReplayExperiment
from sleep_classifier.http_replay_evidence import HTTPReplayRunPlan

ROOT = Path(__file__).resolve().parents[1]


class RecordingShell:
    """Record notebook shell operations without submitting events or starting a process."""

    def __init__(self) -> None:
        """Create empty command evidence and a successful simulated exit status."""
        self.namespace: dict[str, Any] = {}
        self.commands: list[str] = []
        self.magics: list[tuple[str, str]] = []
        self.user_ns: dict[str, int] = {"_exit_code": 0}


    def system(self, command: str) -> None:
        """Record the expanded CLI command without executing it.

        Args:
            command (str): Notebook-generated shell command.
        """
        self.commands.append(command.format_map(self.namespace))


    def run_line_magic(self, name: str, argument: str) -> None:
        """Record directory changes without modifying the process working directory.

        Args:
            name (str): IPython magic name.
            argument (str): Requested directory argument.
        """
        self.magics.append((name, argument.format_map(self.namespace)))


    def __call__(self) -> "RecordingShell":
        """Provide the recording instance through get_ipython without an interactive kernel."""
        return self


def execute_submission_cell(config: Path, enabled: bool, reuse: bool = True) -> RecordingShell:
    """Run the actual notebook control flow with a recording shell and selected experiment.

    Args:
        config (Path): Alternate replay config owned by the synthetic test.
        enabled (bool): Explicit network operation gate.
        reuse (bool): Explicit permission for verified evidence reuse.
    """
    import logging

    notebook = json.loads((ROOT / "notebooks/50_http_session_replay.ipynb").read_text())
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if cell["cell_type"] == "code" and "if RUN_REPLAY:" in "".join(cell["source"]))
    shell = RecordingShell()
    environment: dict[str, Any] = {
        "RUN_REPLAY": enabled, "REUSE_VERIFIED_REPORT": reuse,
        "experiment": HTTPReplayExperiment(config), "HTTPReplayRunPlan": HTTPReplayRunPlan,
        "logger": logging.getLogger("notebook_test"), "get_ipython": shell, "ROOT": ROOT,
    }
    shell.namespace = environment
    transformed = TransformerManager().transform_cell(source)
    exec(compile(transformed, "notebook50_submission", "exec"), environment)
    return shell


def test_completed_evidence_is_reused_without_any_shell_operation(evidence_config: Path) -> None:
    """Prevent a repeated enabled notebook cell from resubmitting its completed session.

    Args:
        evidence_config (Path): Complete synthetic evidence and expected metadata.
    """
    shell = execute_submission_cell(evidence_config, enabled=True)
    assert shell.commands == [] and shell.magics == []


def test_disabled_notebook_never_launches_the_cli(evidence_config: Path) -> None:
    """Keep inspection mode free of network execution even when artifacts exist.

    Args:
        evidence_config (Path): Complete synthetic evidence and expected metadata.
    """
    shell = execute_submission_cell(evidence_config, enabled=False)
    assert shell.commands == [] and shell.magics == []


def test_explicit_no_reuse_stops_before_cli(evidence_config: Path) -> None:
    """Require a fresh destination when the operator declines verified reuse.

    Args:
        evidence_config (Path): Complete synthetic evidence and expected metadata.
    """
    with pytest.raises(FileExistsError):
        execute_submission_cell(evidence_config, enabled=True, reuse=False)


def test_fresh_notebook_uses_the_active_experiment_config(evidence_config: Path) -> None:
    """Generate the command from an alternate config without running a process.

    Args:
        evidence_config (Path): Complete synthetic evidence and expected metadata.
    """
    settings = yaml.safe_load(evidence_config.read_text())
    settings["output_dir"] = "fresh-notebook-output"
    alternate = evidence_config.parent / "alternate.yaml"
    alternate.write_text(yaml.safe_dump(settings))
    shell = execute_submission_cell(alternate, enabled=True)
    assert len(shell.commands) == 1
    assert str(alternate.resolve()) in shell.commands[0]
    assert "configs/http-session-replay.yaml" not in shell.commands[0]
    assert "--run" in shell.commands[0]
    assert not HTTPReplayConfig.load(alternate).output_dir.exists()


def test_offline_notebook_explains_every_cell_and_never_submits_events() -> None:
    """Keep notebook 51 safe for output-free, report-only fresh-kernel execution."""
    notebook = json.loads((ROOT / "notebooks/51_http_replay_evidence.ipynb").read_text())
    cells = notebook["cells"]
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == [] and cell["execution_count"] is None
        explanation = "".join(cells[index - 1]["source"])
        assert cells[index - 1]["cell_type"] == "markdown"
        assert "**What:**" in explanation and "**Why:**" in explanation
        source = "".join(cell["source"])
        assert "experiment.run(" not in source
        if any(line.lstrip().startswith(("!", "%cd")) for line in source.splitlines()):
            assert "skip-execution" in cell["metadata"]["tags"]
    source = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
    assert "RUN_VERIFY_CLI = False" in source
    assert "HTTPReplayEvidence(experiment.config_path).verify()" in source
    assert "EvaluationBundle(" not in source
