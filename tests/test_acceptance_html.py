import json
from copy import deepcopy
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from IPython.core.inputtransformer2 import TransformerManager
from test_http_evidence_notebook import RecordingShell
from test_http_replay_evidence import evidence_config as evidence_config
from test_service_acceptance_report import acceptance_config as acceptance_config
from test_service_acceptance_report import forbid_execution as forbid_execution

from sleep_classifier.acceptance_html import ServiceAcceptanceHTML
from sleep_classifier.service_acceptance_report import ServiceAcceptanceReport

ROOT = Path(__file__).resolve().parents[1]


class MarkupInventory(HTMLParser):
    """Collect actual tags and attributes without treating escaped text as markup."""

    def __init__(self) -> None:
        """Initialize a standard-library parser and empty structural evidence."""
        super().__init__()
        self.tags: list[str] = []
        self.attributes: list[tuple[str, str | None]] = []


    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Retain parsed elements and attributes for security and accessibility assertions.

        Args:
            tag (str): Actual element name.
            attrs (list[tuple[str, str | None]]): Parsed attributes.
        """
        self.tags.append(tag)
        self.attributes.extend(attrs)


def test_render_is_deterministic_and_preserves_input(acceptance_config: Path) -> None:
    """Create the standalone page without changing verified data or creating report output.

    Args:
        acceptance_config (Path): Complete synthetic evidence selected by the real builder.
    """
    experiment = ServiceAcceptanceReport(acceptance_config)
    report = experiment.build()
    before = deepcopy(report)
    first = ServiceAcceptanceHTML(report).render()
    assert first == ServiceAcceptanceHTML(report).render()
    assert report == before
    assert not experiment.settings.output_dir.exists()
    assert "Saved service evidence" in first and "Saved evidence verified" in first
    assert "current readiness" in first
    assert "/Users/" not in first and "session_token" not in first


def test_html_has_no_active_or_remote_content(acceptance_config: Path) -> None:
    """Keep the exported page static, self-contained, and accessible.

    Args:
        acceptance_config (Path): Complete synthetic evidence selected by the real builder.
    """
    report = ServiceAcceptanceReport(acceptance_config).build()
    parser = MarkupInventory()
    parser.feed(ServiceAcceptanceHTML(report).render())
    assert not {"script", "iframe", "img", "link", "object", "embed"}.intersection(parser.tags)
    assert all(not name.lower().startswith("on") for name, _ in parser.attributes)
    assert not any(name in {"src", "href"} for name, _ in parser.attributes)
    assert ("lang", "en") in parser.attributes
    assert "caption" in parser.tags and ("scope", "col") in parser.attributes


def test_renderer_escapes_all_variable_text(acceptance_config: Path) -> None:
    """Prevent evidence strings from introducing markup, events, or script elements.

    Args:
        acceptance_config (Path): Complete synthetic evidence selected by the real builder.
    """
    report = ServiceAcceptanceReport(acceptance_config).build()
    attack = '</code><script>alert("unsafe")</script><img src=x onerror=alert(1)>'
    report["bundle"]["bundle_id"] = attack
    report["lifecycle"]["cases"][0]["name"] = attack
    report["limitations"].append(attack)
    report["provenance"]["malicious_label"] = attack
    rendered = ServiceAcceptanceHTML(report).render()
    assert "&lt;script&gt;" in rendered and attack not in rendered
    parser = MarkupInventory()
    parser.feed(rendered)
    assert "script" not in parser.tags and "img" not in parser.tags


def test_renderer_does_not_invent_cpu_parity(acceptance_config: Path) -> None:
    """Keep manifests without saved CPU validation visibly distinct.

    Args:
        acceptance_config (Path): Complete synthetic evidence selected by the real builder.
    """
    report = ServiceAcceptanceReport(acceptance_config).build()
    report["bundle"]["backend_validation"] = None
    rendered = ServiceAcceptanceHTML(report).render()
    assert "No version-1.1 CPU parity record" in rendered
    assert "Maximum probability difference" not in rendered


def execute_export_cell(
    config: Path, enabled: bool, notebook_name: str = "53_service_acceptance_report.ipynb",
) -> RecordingShell:
    """Execute notebook 53's actual publication gate without starting a process.

    Args:
        config (Path): Alternate validated evidence configuration.
        enabled (bool): Explicit report publication gate.
        notebook_name (str): Source notebook containing the publication gate.
    """
    import logging

    notebook = json.loads((ROOT / "notebooks" / notebook_name).read_text())
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if cell["cell_type"] == "code" and "elif RUN_EXPORT:" in "".join(cell["source"]))
    shell = RecordingShell()
    environment: dict[str, Any] = {
        "RUN_EXPORT": enabled, "experiment": ServiceAcceptanceReport(config),
        "logger": logging.getLogger("acceptance_notebook_test"), "ROOT": ROOT,
        "get_ipython": shell,
    }
    shell.namespace = environment
    transformed = TransformerManager().transform_cell(source)
    exec(compile(transformed, "notebook53_export", "exec"), environment)
    return shell


def test_notebook_export_uses_active_config(acceptance_config: Path) -> None:
    """Generate the enabled export command from a nondefault experiment.

    Args:
        acceptance_config (Path): Complete synthetic evidence and fresh output settings.
    """
    shell = execute_export_cell(acceptance_config, enabled=True)
    assert len(shell.commands) == 1 and str(acceptance_config) in shell.commands[0]
    assert "--run" in shell.commands[0]
    assert "configs/service-acceptance-report.yaml" not in shell.commands[0]
    assert not ServiceAcceptanceReport(acceptance_config).settings.output_dir.exists()


def test_notebook_inspection_does_not_publish(acceptance_config: Path) -> None:
    """Keep the default disabled gate free of filesystem publication or shell operations.

    Args:
        acceptance_config (Path): Complete synthetic evidence and fresh output settings.
    """
    shell = execute_export_cell(acceptance_config, enabled=False)
    assert shell.commands == [] and shell.magics == []


def test_notebook_preserves_existing_output(acceptance_config: Path) -> None:
    """Stop another publication attempt even when the operator enables export again.

    Args:
        acceptance_config (Path): Complete synthetic evidence and fresh output settings.
    """
    experiment = ServiceAcceptanceReport(acceptance_config)
    experiment.settings.output_dir.mkdir()
    shell = execute_export_cell(acceptance_config, enabled=True)
    assert shell.commands == [] and shell.magics == []


def test_notebook_is_explained_and_report_only_by_default() -> None:
    """Explain all code cells and keep setup and publication skipped in HTML generation."""
    notebook = json.loads((ROOT / "notebooks/53_service_acceptance_report.ipynb").read_text())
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
    assert 'sandbox=""' in source and "escape(preview, quote=True)" in source


def test_notebook_preview_uses_iframe_without_recommendation(acceptance_config: Path) -> None:
    """Keep the sandboxed srcdoc preview free of the HTML iframe recommendation.

    Args:
        acceptance_config (Path): Complete synthetic evidence selected by the real builder.
    """
    import logging
    import warnings
    from html import escape

    from IPython.display import IFrame

    notebook = json.loads((ROOT / "notebooks/53_service_acceptance_report.ipynb").read_text())
    source = next("".join(c["source"]) for c in notebook["cells"]
                  if c["cell_type"] == "code" and "summary = None" in "".join(c["source"]))
    frames: list[Any] = []
    environment: dict[str, Any] = {
        "experiment": ServiceAcceptanceReport(acceptance_config),
        "ServiceAcceptanceHTML": ServiceAcceptanceHTML, "IFrame": IFrame, "escape": escape,
        "display": frames.append, "logger": logging.getLogger("acceptance_preview_test"),
    }
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        exec(compile(source, "notebook53_preview", "exec"), environment)
        rendered = frames[0]._repr_html_()
    assert len(frames) == 1 and isinstance(frames[0], IFrame)
    assert not any("IFrame" in str(item.message) for item in captured)
    parser = MarkupInventory()
    parser.feed(rendered)
    attributes = dict(parser.attributes)
    assert attributes["sandbox"] == "" and attributes["src"] == "about:blank"
    assert attributes["srcdoc"] == environment["preview"]
