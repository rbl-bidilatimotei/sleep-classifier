from html import escape
from typing import Any

_STYLE = """
:root { color-scheme: light; font-family: system-ui, -apple-system, sans-serif;
  color: #17283e; background: #f3f5f8; line-height: 1.55; }
* { box-sizing: border-box; }
body { margin: 0; }
header { background: #17283e; color: white; padding: 2.5rem max(1.5rem, calc((100% - 1120px)/2)); }
header p { color: #d7e3ef; max-width: 760px; }
h1 { margin: .4rem 0; font-size: clamp(1.8rem, 4vw, 2.7rem); line-height: 1.2; }
h2 { font-size: 1.3rem; margin-top: 0; }
.eyebrow { font-size: .8rem; letter-spacing: .12em; text-transform: uppercase; }
main { max-width: 1184px; padding: 2rem; margin: auto; }
section { background: white; border: 1px solid #dfe5ec; border-radius: 12px;
  padding: 1.5rem; margin-bottom: 1.5rem; overflow-wrap: anywhere; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; }
.metric { padding: 1.1rem; background: #f6f8fb; border-radius: 8px; }
.metric strong { display: block; font-size: 1.7rem; }
.metric span, .muted { color: #53647a; }
.badge { display: inline-block; padding: .2rem .65rem; border-radius: 30px;
  background: #e7f6ed; color: #145c37; font-weight: 650; font-size: .85rem; }
table { width: 100%; border-collapse: collapse; margin-top: 1rem; }
caption { text-align: left; color: #53647a; margin-bottom: .6rem; }
th, td { padding: .7rem .6rem; border-bottom: 1px solid #e4e9ef; text-align: left;
  vertical-align: top; font-weight: 400; }
thead th { background: #f5f7fa; font-weight: 650; }
tbody th { font-weight: 600; }
code { font-family: ui-monospace, monospace; font-size: .85rem; overflow-wrap: anywhere; }
.scope { background: #fffaf0; border-color: #e7d8b7; }
a { color: #1c5e9d; }
footer { color: #53647a; padding-bottom: 2rem; font-size: .9rem; }
@media (max-width: 640px) { main { padding: 1rem; } section { padding: 1rem; }
  th, td { padding: .5rem .3rem; font-size: .85rem; } }
@media print { :root { background: white; } header { color: #17283e; background: white;
  padding: 1rem 0; } header p { color: #53647a; } main { padding: 0; }
  section { break-inside: avoid; border-radius: 0; } }
"""


class ServiceAcceptanceHTML:
    """Render verified aggregate evidence as a deterministic, self-contained HTML page."""

    def __init__(self, report: dict[str, Any]) -> None:
        """Retain the builder's validated report without reading files or requesting services.

        Args:
            report (dict[str, Any]): Verified saved-evidence summary from the report builder.
        """
        self.report = report


    def render(self) -> str:
        """Return escaped HTML without scripts, external assets, or live readiness claims."""
        bundle = self.report["bundle"]
        sections = [self._overview(), self._bundle(), self._replay(), self._lifecycle()]
        if "idle_expiry" in self.report:
            sections.append(self._idle_expiry())
        if "response_loss_recovery" in self.report:
            sections.append(self._recovery())
        sections.extend((self._provenance(), self._scope()))
        return (
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>Sleep classifier — saved service evidence</title>'
            f'<style>{_STYLE}</style></head><body><header>'
            '<div class="eyebrow">Sleep classifier · evaluation artifact</div>'
            '<h1>Saved service evidence</h1>'
            '<p>One offline review of the bundle, completed HTTP replay, '
            'and session lifecycle audit.</p>'
            f'<p><code>{escape(str(bundle["bundle_id"]))}</code></p></header>'
            '<main id="content">' + "".join(sections)
            + '<footer>Generated from validated saved files. No live service check was performed '
            'to build this page. No accuracy result is added.</footer></main></body></html>\n'
        )


    @staticmethod
    def _metric(label: str, value: Any) -> str:
        """Escape a compact metric without interpreting its value as markup.

        Args:
            label (str): Plain-language measurement label.
            value (Any): Validated scalar displayed as text.
        """
        return (f'<div class="metric"><strong>{escape(str(value))}</strong>'
                f'<span>{escape(label)}</span></div>')


    @staticmethod
    def _table(caption: str, headers: list[str], rows: list[list[str]]) -> str:
        """Render accessible table cells with all variable content escaped.

        Args:
            caption (str): Table purpose.
            headers (list[str]): Column headings.
            rows (list[list[str]]): Plain-text cells with the first column as a row heading.
        """
        headings = "".join(f'<th scope="col">{escape(value)}</th>' for value in headers)
        body = []
        for row in rows:
            cells = f'<th scope="row">{escape(row[0])}</th>'
            cells += "".join(f'<td>{escape(value)}</td>' for value in row[1:])
            body.append(f"<tr>{cells}</tr>")
        return (f'<table><caption>{escape(caption)}</caption><thead><tr>{headings}</tr></thead>'
                f'<tbody>{"".join(body)}</tbody></table>')


    def _overview(self) -> str:
        """Summarize verified saved evidence without implying current service availability."""
        replay, lifecycle = self.report["replay"], self.report["lifecycle"]
        cards = self._metric("Accepted replay events", replay["accepted_events"])
        cards += self._metric("Saved prediction records", replay["predicted_epochs"])
        cards += self._metric("Saved coverage skips", replay["skipped_epochs"])
        cards += self._metric("Passed lifecycle cases", lifecycle["completed_cases"])
        if "idle_expiry" in self.report:
            idle_cases = self.report["idle_expiry"]["completed_cases"]
            cards += self._metric("Passed idle cases", idle_cases)
        return ('<section><span class="badge">Saved evidence verified</span>'
                '<h2>Review summary</h2><p>This page describes completed local evidence. '
                'It does not measure current readiness or authenticate the remote runtime.</p>'
                f'<div class="cards">{cards}</div></section>')


    def _bundle(self) -> str:
        """Describe expected bundle identity and any saved native CPU parity evidence."""
        bundle = self.report["bundle"]
        rows = [["Artifact role", str(bundle["artifact_role"])],
                ["Declared device", str(bundle["declared_device"])],
                ["Expected source revision", str(bundle["runtime"]["source_revision"])],
                ["Checkpoint SHA-256", str(bundle["checkpoint_sha256"])]]
        content = self._table("Expected local metadata, not remote attestation",
                              ["Field", "Value"], rows)
        parity = bundle.get("backend_validation")
        if parity is not None:
            parity_rows = [
                ["Recorded reference epochs", str(parity["validation_epochs"])],
                ["Maximum probability difference", str(parity["maximum_probability_difference"])],
                ["Absolute tolerance", str(parity["absolute_tolerance"])],
                ["Class disagreements", str(parity["prediction_disagreements"])],
            ]
            content += self._table("Saved native CPU parity in the manifest", ["Measure", "Value"],
                                   parity_rows)
            content += ('<p class="muted">This is retained native parity evidence. '
                        'It is not a new Linux replay or a new numerical comparison.</p>')
        else:
            content += '<p>No version-1.1 CPU parity record is supplied in this manifest.</p>'
        return f'<section><h2>Bundle identity and saved parity</h2>{content}</section>'


    def _replay(self) -> str:
        """Present aggregate saved replay counts and the meaning of its integrity claim."""
        replay = self.report["replay"]
        rows = [["Accepted events", str(replay["accepted_events"])],
                ["Response records", str(replay["response_records"])],
                ["Prediction records", str(replay["predicted_epochs"])],
                ["Coverage skips", str(replay["skipped_epochs"])],
                ["Automatic retries", str(replay["automatic_retries"])],
                ["Reported state SHA-256",
                 str(replay["server_reported_integrity"]["state_sha256"])]]
        return ('<section><h2>Completed HTTP replay</h2>'
                + self._table("Verified aggregate saved response evidence",
                              ["Measure", "Value"], rows)
                + '<p class="muted">Token-free records omit HTTP ownership envelopes and exact '
                'request-to-record associations. Model integrity remains a server claim.</p>'
                '</section>')


    def _lifecycle(self) -> str:
        """Present each fixed lifecycle case and distinguish cancellation from completion."""
        lifecycle = self.report["lifecycle"]
        rows = [[str(case["name"]), str(case["expected_status"]), str(case["actual_status"]),
                 "Passed" if case["passed"] else "Failed"] for case in lifecycle["cases"]]
        return ('<section><h2>Session lifecycle audit</h2>'
                f'<p>{escape(str(lifecycle["request_count"]))} recorded requests, '
                'including readiness. '
                'The audit requested no sensor observations or prediction epochs.</p>'
                + self._table("Fixed sequential protocol probes",
                              ["Case", "Expected", "Recorded", "Result"], rows)
                + '<p class="muted">Cancellation did not claim session completion. '
                'Only the fresh recovery session supplied terminal integrity.</p></section>')


    def _idle_expiry(self) -> str:
        """Display strictly validated saved idle cases and the decisive response margin."""
        idle = self.report["idle_expiry"]
        timing = idle["timing"]
        cutoff = min(timing["earliest_possible_refreshed_deadline_seconds"],
                     timing["wrong_owner_request_start_seconds"]
                     + timing["declared_idle_timeout_seconds"])
        margin = cutoff - timing["expired_owner_response_end_seconds"]
        values = [
            ["Declared audit timeout", timing["declared_idle_timeout_seconds"]],
            ["Wrong-owner request start", timing["wrong_owner_request_start_seconds"]],
            ["Readiness response end", timing["post_idle_readiness_response_end_seconds"]],
            ["Decisive request start", timing["expired_owner_request_start_seconds"]],
            ["Decisive response end", timing["expired_owner_response_end_seconds"]],
            ["Earliest possible refreshed deadline", cutoff],
            ["Remaining final-response margin", margin],
        ]
        rows = [[str(label), f"{value:.6f} s"] for label, value in values]
        cases = [[str(case["name"]), str(case["expected_status"]), str(case["actual_status"]),
                  "Passed" if case["passed"] else "Failed"] for case in idle["cases"]]
        content = self._idle_timeline(timing, cutoff, margin)
        content += self._table("Relative wall-clock offsets from the accepted owner start",
                               ["Observation", "Offset or duration"], rows)
        content += self._table("Saved idle audit cases", ["Case", "Expected", "Recorded", "Result"],
                               cases)
        return ('<section><h2>Idle expiry and decisive response window</h2>'
                '<p>This is the dedicated short-timeout audit profile. The result remains '
                'conditional on that declared configuration.</p>' + content
                + '<p class="muted">The timing record is version 1.1. A legacy readiness-only '
                'flag is insufficient. No sensor events or prediction epochs were requested.</p>'
                '</section>')


    @staticmethod
    def _idle_timeline(timing: dict[str, Any], cutoff: float, margin: float) -> str:
        """Draw a static accessible timeline without scripts or external assets.

        Args:
            timing (dict[str, Any]): Verified finite saved timing values.
            cutoff (float): Conservative earliest possible refreshed deadline.
            margin (float): Strictly positive duration after the decisive response.
        """
        maximum = cutoff * 1.08
        points = {
            "wrong": 24 + 624 * timing["wrong_owner_request_start_seconds"] / maximum,
            "idle": 24 + 624 * timing["declared_idle_timeout_seconds"] / maximum,
            "response": 24 + 624 * timing["expired_owner_response_end_seconds"] / maximum,
            "cutoff": 24 + 624 * cutoff / maximum,
        }
        wrong, idle, response, end = (
            points[key] for key in ("wrong", "idle", "response", "cutoff")
        )
        return (
            '<svg viewBox="0 0 672 160" role="img" aria-labelledby="idle-timeline-title" '
            'style="display:block;width:100%;height:auto">'
            '<title id="idle-timeline-title">Saved decisive response before the possible '
            'refreshed deadline; times are relative to accepted owner start</title>'
            '<line x1="24" y1="82" x2="648" y2="82" stroke="#b6c3d1" stroke-width="2"/>'
            f'<line x1="{response:.3f}" y1="82" x2="{end:.3f}" y2="82" '
            'stroke="#198754" stroke-width="7"/>'
            f'<line x1="{idle:.3f}" y1="44" x2="{idle:.3f}" y2="100" '
            'stroke="#6b7b90" stroke-dasharray="4 4"/>'
            f'<circle cx="{wrong:.3f}" cy="82" r="5" fill="#2866a0"/>'
            f'<circle cx="{response:.3f}" cy="82" r="6" fill="#198754"/>'
            f'<line x1="{end:.3f}" y1="65" x2="{end:.3f}" y2="100" stroke="#17283e"/>'
            '<g fill="#17283e" font-size="13">'
            '<text x="24" y="115">Start</text>'
            f'<text x="{wrong:.3f}" y="48" text-anchor="middle">Wrong owner</text>'
            f'<text x="{idle:.3f}" y="122" text-anchor="middle">Declared idle</text>'
            f'<text x="{response:.3f}" y="28" text-anchor="end">Decisive rejection</text>'
            f'<text x="{end:.3f}" y="146" text-anchor="end">Possible refreshed deadline</text>'
            f'<text x="648" y="55" text-anchor="end">{margin:.3f} s margin</text>'
            '</g></svg>'
        )


    def _recovery(self) -> str:
        """Show the two recovery cases with their own audited CPU package identity."""
        recovery = self.report["response_loss_recovery"]
        rows = []
        for label, key in (("Healthy control", "control"), ("Accepted reply loss", "fault")):
            case = recovery[key]
            rows.append([label, *[str(case[field]) for field in (
                "accepted_events", "event_requests", "retries", "duplicate_records_released",
            )]])
        bundle_id = escape(recovery["bundle_id"])
        revision = escape(recovery["runtime"]["source_revision"])
        sequence = escape(str(recovery["fault_sequence"]))
        return (
            '<section><h2>Response-loss recovery</h2>'
            f'<p>CPU bundle <code>{bundle_id}</code> at revision <code>{revision}</code>.</p>'
            + self._table("Recorded recovery audit", ["Case", "Accepted events", "Requests",
                                                     "Retries", "Duplicate records"], rows)
            + f'<p>The sole retry recovered the exact prediction reply at sequence {sequence}. '
            'The ordered records matched both the control and the verified HTTP replay '
            'after updating the bundle ID.</p></section>'
        )


    def _provenance(self) -> str:
        """Expose exact source digests without local paths or credential-bearing values."""
        rows = [[name, str(value)] for name, value in self.report["provenance"].items()]
        return ('<section><h2>Source provenance</h2>'
                + self._table("SHA-256 digests of the verified saved files",
                              ["Source", "Digest"], rows)
                + '<p class="muted">Digests bind this report to local bytes. '
                'They do not authenticate those bytes against a trusted signature.</p></section>')


    def _scope(self) -> str:
        """Keep the verified report's interpretation limits visible in the exported page."""
        limits = "".join(f"<li>{escape(str(value))}</li>" for value in self.report["limitations"])
        return f'<section class="scope"><h2>Scope and limits</h2><ul>{limits}</ul></section>'
