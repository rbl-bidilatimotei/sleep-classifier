import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree

from test_acceptance_html import MarkupInventory, execute_export_cell
from test_http_replay_evidence import evidence_config as evidence_config
from test_service_acceptance_idle import acceptance_idle_config as acceptance_idle_config
from test_service_acceptance_report import acceptance_config as acceptance_config
from test_service_acceptance_report import forbid_execution as forbid_execution

from sleep_classifier.acceptance_html import ServiceAcceptanceHTML
from sleep_classifier.service_acceptance_report import ServiceAcceptanceReport

ROOT = Path(__file__).resolve().parents[1]
NAME = "56_acceptance_idle_evidence.ipynb"


def test_idle_panel_contains_verified_margin_and_cases(acceptance_idle_config: Path) -> None:
    """Display selected saved idle evidence without changing source data or publishing output.

    Args:
        acceptance_idle_config (Path): Complete paired replay, lifecycle, and idle evidence.
    """
    experiment = ServiceAcceptanceReport(acceptance_idle_config)
    report = experiment.build()
    rendered = ServiceAcceptanceHTML(report).render()
    timing = report["idle_expiry"]["timing"]
    cutoff = min(timing["earliest_possible_refreshed_deadline_seconds"],
                 timing["wrong_owner_request_start_seconds"]
                 + timing["declared_idle_timeout_seconds"])
    margin = cutoff - timing["expired_owner_response_end_seconds"]
    assert "Idle expiry and decisive response window" in rendered
    assert f"{margin:.6f} s" in rendered
    assert "Passed idle cases" in rendered
    assert "expired_owner_rejected" in rendered
    assert not experiment.settings.output_dir.exists()
    assert "session_token" not in rendered and "/Users/" not in rendered
    assert ServiceAcceptanceHTML(report).render() == rendered


def test_idle_timeline_is_accessible_and_static(acceptance_idle_config: Path) -> None:
    """Keep the new timeline self-contained and expose an accessible description.

    Args:
        acceptance_idle_config (Path): Complete selected saved evidence.
    """
    report = ServiceAcceptanceReport(acceptance_idle_config).build()
    rendered = ServiceAcceptanceHTML(report).render()
    parser = MarkupInventory()
    parser.feed(rendered)
    assert not {"script", "iframe", "object", "embed", "img", "link"}.intersection(parser.tags)
    assert all(not name.startswith("on") for name, _ in parser.attributes)
    assert not any(name in {"href", "src"} for name, _ in parser.attributes)
    assert ("role", "img") in parser.attributes
    svg = rendered[rendered.index("<svg"):rendered.index("</svg>") + len("</svg>")]
    tree = ElementTree.fromstring(svg)
    title = tree.find("title")
    assert title is not None and title.text and "decisive response" in title.text
    assert tree.attrib["aria-labelledby"] == title.attrib["id"]
    assert all(0 <= float(node.attrib["x1"]) <= 672 for node in tree.findall("line"))


def test_idle_text_is_escaped(acceptance_idle_config: Path) -> None:
    """Prevent a copied evidence label from becoming active page content.

    Args:
        acceptance_idle_config (Path): Complete selected saved evidence.
    """
    report = ServiceAcceptanceReport(acceptance_idle_config).build()
    attack = '<script>alert("unsafe")</script>'
    report["idle_expiry"]["cases"][0]["name"] = attack
    rendered = ServiceAcceptanceHTML(report).render()
    assert attack not in rendered and "&lt;script&gt;" in rendered


def test_legacy_html_matches_archived_bytes() -> None:
    """Preserve the original operator page without needing datasets or a checkpoint fixture."""
    folder = ROOT / "docs/experiments/service-acceptance-2026-12-10"
    report = json.loads((folder / "report.json").read_text())
    verification = json.loads((folder / "verification.json").read_text())
    rendered = ServiceAcceptanceHTML(report).render().encode("utf-8")
    assert hashlib.sha256(rendered).hexdigest() == verification["output_html_sha256"]
    assert "Idle expiry and decisive response window" not in rendered.decode("utf-8")


def test_extended_export_uses_active_config(acceptance_idle_config: Path) -> None:
    """Generate the selected export command without running a process or publishing output.

    Args:
        acceptance_idle_config (Path): Alternate selected evidence and fresh output location.
    """
    shell = execute_export_cell(acceptance_idle_config, enabled=True, notebook_name=NAME)
    assert len(shell.commands) == 1 and str(acceptance_idle_config) in shell.commands[0]
    assert "--run" in shell.commands[0]
    assert "configs/service-acceptance-report-idle.yaml" not in shell.commands[0]
    assert not ServiceAcceptanceReport(acceptance_idle_config).settings.output_dir.exists()


def test_disabled_extended_export_is_read_only(acceptance_idle_config: Path) -> None:
    """Keep the default gate free of subprocess or publication effects.

    Args:
        acceptance_idle_config (Path): Alternate selected evidence and fresh output location.
    """
    shell = execute_export_cell(acceptance_idle_config, enabled=False, notebook_name=NAME)
    assert shell.commands == [] and shell.magics == []


def test_existing_extended_export_is_preserved(acceptance_idle_config: Path) -> None:
    """Preserve even an incomplete destination instead of trying an automatic export.

    Args:
        acceptance_idle_config (Path): Alternate selected evidence and fresh output location.
    """
    experiment = ServiceAcceptanceReport(acceptance_idle_config)
    experiment.settings.output_dir.mkdir()
    shell = execute_export_cell(acceptance_idle_config, enabled=True, notebook_name=NAME)
    assert shell.commands == [] and shell.magics == []


def test_notebook_is_explained_and_offline_by_default() -> None:
    """Keep setup and publication skipped while safe cells only inspect saved evidence."""
    notebook = json.loads((ROOT / "notebooks" / NAME).read_text())
    cells = notebook["cells"]
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == [] and cell["execution_count"] is None
        assert cells[index - 1]["cell_type"] == "markdown"
        explanation = "".join(cells[index - 1]["source"])
        assert "**What:**" in explanation and "**Why:**" in explanation
        source = "".join(cell["source"])
        if any(line.lstrip().startswith(("!", "%cd")) for line in source.splitlines()):
            assert "skip-execution" in cell["metadata"]["tags"]
    source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert "RUN_SETUP = False" in source and "RUN_EXPORT = False" in source
    assert "summary = experiment.build()" in source
    assert "experiment.idle.settings.output_dir" in source
    assert "EvaluationBundle(" not in source
