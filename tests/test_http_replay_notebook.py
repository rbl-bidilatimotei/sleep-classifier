import json
from pathlib import Path

from sleep_classifier.http_replay import HTTPReplayConfig

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_defaults_to_explained_metadata_only_inspection() -> None:
    """Keep every operation opt-in and explain each code cell without notebook dependencies."""
    notebook = json.loads((ROOT / "notebooks/50_http_session_replay.ipynb").read_text())
    cells = notebook["cells"]
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == [] and cell["execution_count"] is None
        assert index > 0 and cells[index - 1]["cell_type"] == "markdown"
        explanation = "".join(cells[index - 1]["source"])
        assert "**What:**" in explanation and "**Why:**" in explanation
        source = "".join(cell["source"])
        if any(line.lstrip().startswith(("!", "%cd")) for line in source.splitlines()):
            assert "skip-execution" in cell["metadata"]["tags"]
    source = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
    assert "RUN_REPLAY = False" in source
    assert "experiment.config_path" in source
    assert "inspect_bundle(" in source and "EvaluationBundle(" not in source
    assert 'expected_manifest["runtime"]["source_revision"]' in source
    assert "HTTPReplayEvidence(experiment.config_path).verify()" in source
    assert "HTTPReplayRunPlan(" in source and "REUSE_VERIFIED_REPORT = True" in source


def test_default_client_config_uses_synthetic_input_and_fresh_evidence() -> None:
    """Bind the example to the retained operator CPU bundle without training settings."""
    settings = HTTPReplayConfig.load(ROOT / "configs/http-session-replay.yaml")
    assert settings.base_url == "http://127.0.0.1:8000"
    assert settings.events_path.resolve() == ROOT / "examples/raw-session/session.jsonl"
    assert settings.bundle_dir.name == "motion-seed42-fold01-cpu-v1.1"
    assert settings.output_dir.resolve() == ROOT / "artifacts/http-session-replay/run-01"
    assert settings.max_line_bytes == 4096 and settings.max_events == 1000
