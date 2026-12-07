import ast
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from sleep_classifier import bundle_export, bundle_loader
from sleep_classifier.bundle_export import BundleExportConfig
from sleep_classifier.service_config import ServiceConfig

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/49_cpu_bundle_validation.ipynb"


def notebook_cells() -> list[dict[str, Any]]:
    """Read the source notebook without adding a notebook dependency to synthetic CI."""
    return json.loads(NOTEBOOK.read_text())["cells"]


def cell_source(cell: dict[str, Any]) -> str:
    """Normalize source storage for notebook contract checks.

    Args:
        cell (dict[str, Any]): Markdown or code cell from the notebook JSON.
    """
    return "".join(cell["source"])


def test_cpu_notebook_defaults_keep_operations_operator_controlled() -> None:
    """Keep installation, export, and Docker execution disabled in the committed source."""
    cells = notebook_cells()
    first = next(cell for cell in cells if cell["cell_type"] == "code")
    flags = {node.targets[0].id: ast.literal_eval(node.value)
             for node in ast.walk(ast.parse(cell_source(first)))
             if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
             and node.targets[0].id.startswith("RUN_")}
    assert flags == {"RUN_SETUP": False, "RUN_EXPORT": False, "RUN_DOCKER": False}
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        assert not cell["outputs"] and cell["execution_count"] is None
        previous = cells[index - 1]
        assert previous["cell_type"] == "markdown"
        assert "**What:**" in cell_source(previous) and "**Why:**" in cell_source(previous)
        source = cell_source(cell)
        if any(line.lstrip().startswith("!") for line in source.splitlines()):
            assert "skip-execution" in cell["metadata"].get("tags", [])
            assert "_exit_code" in source
        if any(operation in source for operation in (
            "exporter.validate_start(", "exporter.read_existing(", "create_replay(", ".prepare(",
        )):
            assert "skip-execution" in cell["metadata"].get("tags", [])
            assert "if RUN_EXPORT:" in source or "if RUN_DOCKER:" in source
        assert "--train" not in source and "allow-live-agent" not in source


def test_cpu_notebook_configs_share_the_explicit_fixed_profile() -> None:
    """Match the CPU export and service destination without reading model or sensor artifacts."""
    export = BundleExportConfig.load(ROOT / "configs/cpu-service-bundle.yaml")
    service = ServiceConfig.load(ROOT / "configs/service-cpu.yaml")
    assert export.device == "cpu" and export.fold == "fold-01"
    assert export.bundle_id == "motion-seed42-fold01-cpu-v1.1"
    assert service.bundle_dir is not None
    assert service.bundle_dir.resolve() == export.output_dir / export.bundle_id


def test_report_only_cells_do_not_restore_models_or_read_prepared_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute report-only Python cells in an empty checkout with data/model operations trapped.

    Args:
        tmp_path (Path): Temporary root containing only copied settings.
        monkeypatch (pytest.MonkeyPatch): Scoped environment, import-path, and operation guards.
    """
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'report-fixture'\n")
    (tmp_path / "configs").mkdir()
    for name in ("cpu-service-bundle.yaml", "service-cpu.yaml"):
        (tmp_path / "configs" / name).write_bytes((ROOT / "configs" / name).read_bytes())
    exporter = Mock(side_effect=AssertionError("Report attempted a source export operation"))
    inspect = Mock(side_effect=AssertionError("No bundle exists in this empty report fixture"))
    monkeypatch.setattr(bundle_export, "EvaluationBundleExporter", exporter)
    monkeypatch.setattr(bundle_loader, "inspect_bundle", inspect)
    monkeypatch.setenv("SLEEP_CLASSIFIER_ROOT", str(tmp_path))
    monkeypatch.setattr(sys, "path", list(sys.path))
    namespace: dict[str, Any] = {"__name__": "__main__", "display": Mock()}
    for cell in notebook_cells():
        if (cell["cell_type"] == "code"
                and "skip-execution" not in cell["metadata"].get("tags", [])):
            exec(compile(cell_source(cell), str(NOTEBOOK), "exec"), namespace)
    exporter.assert_not_called()
    inspect.assert_not_called()
    assert namespace["manifest"] is None and namespace["probe_report"] is None
    assert not (tmp_path / "artifacts").exists()
