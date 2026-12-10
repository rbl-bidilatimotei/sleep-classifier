# Saved service acceptance report: offline preflight

Execution and review date: 2026-12-10.
The [verification record](verification.json) describes the local offline publication.
The [combined JSON](report.json) records source hashes and validated aggregate claims.
The HTML remains local at `artifacts/service-acceptance-preflight-2026-12-10/run-01/index.html`.

## Findings

The page combines the operator's seventy-six-event replay and eleven successful lifecycle cases.
The same expected bundle manifest, checkpoint, runtime metadata, and reported fixed-state claims bind both reports.
The bundle contributes its saved native CPU parity record. No new Linux replay or accuracy result is inferred.

The builder and publisher pass with HTTP client construction, checkpoint restoration, and local runtime verification forbidden.
Source report and response bytes remain unchanged. The default operator export directory remains fresh.
The JSON and HTML export together through exclusive atomic publication.
No live requests, model inference, training, GPU use, or final-test observation reads occurred during this preflight.

## Validation and scope

The economical synthetic selection passes 662 tests. Ruff and whitespace checks pass.
Tests reject corrupt claims, mismatched bundles, contradictory integrity hashes, configuration drift, symlinks, and publication races.
Renderer tests check deterministic output, escaping, accessible tables, and absence of scripts or external assets.
Notebook tests exercise the actual export gate with alternate settings, disabled publication, and existing output.
Notebook 53 passes fresh-kernel report-only execution. Its setup and publication cells stay disabled and skipped.

Browser security policy blocks local-file preview in the automation tool. Visual inspection was not completed.
HTML structure and escaping tests pass; the local page is available for operator review.

This view validates saved claims. It does not measure live readiness or independently attest the remote runtime or weights.
The reports omit HTTP origin, ownership envelopes, and negative response bodies.
Source hashes bind local bytes but do not authenticate them with a trusted signature.
The production model, feature pipeline, API, and final-test policy remain unchanged.
