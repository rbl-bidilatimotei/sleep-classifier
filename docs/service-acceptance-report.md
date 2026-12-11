# Saved service acceptance report

This milestone combines validated local bundle, completed HTTP replay, and lifecycle evidence into one review page.
It adds a JSON summary and self-contained HTML. No dashboard service, new framework, or dependency is required.
The page describes saved evidence. It does not check current readiness or approve a clinical model.

## Selected evidence

`configs/service-acceptance-report.yaml` selects the existing replay and lifecycle configurations and a fresh output directory.
Both reports must pass their strict offline verifiers and match the exact same expected manifest, checkpoint, and declared runtime.
Their reported fixed-state integrity claims must also agree. This checks consistency, not independent model attestation.
The builder checks bounded file hashes before and after verification, rendering, and publication.
It rejects changed inputs, configuration drift, mismatched bundles, incomplete evidence, and failed cases.
The lifecycle report verifier checks all eleven fixed cases, request counts, statuses, and reported recovery integrity.

The page includes:

- Expected evaluation-bundle identity and declared runtime
- Saved native CPU parity from the bundle manifest, when supplied
- Completed replay counts and coverage skips
- Every lifecycle case with expected and recorded statuses
- SHA-256 provenance for the manifest, both reports, and saved replay responses
- Explicit limits on what the saved evidence proves

No raw observations, ownership tokens, source filesystem paths, or request headers enter the exported summary.
The HTML escapes variable content and uses no scripts, external fonts, or remote assets.

## Preview without writing files

Open notebook 53 in the project environment. Run its safe inspection cells.
The default setup and export flags are false. Its preview is rendered in a sandboxed iframe to isolate styles.
The `ServiceAcceptanceReport.build()` method returns the same validated summary without creating output.
No server must be running. Do not rerun training, export a new model, or repeat the live HTTP tests for this report.

## Publish JSON and HTML

1. Keep the saved notebook-50 and notebook-52 results at their configured paths.
2. Keep the expected bundle files available for hash inspection.
3. Check `configs/service-acceptance-report.yaml`.
4. Use a fresh output directory for each intentional export.
5. Run the explicit publication command.

```bash
uv run --locked --no-sync --group service --extra cpu python -u \
  -m sleep_classifier.service_acceptance_report \
  --config configs/service-acceptance-report.yaml --run
```

6. Open `index.html` in the published directory.
7. Keep `report.json` with the page for machine-readable provenance.

Alternatively, enable `RUN_EXPORT` in notebook 53. HTML notebook generation skips that publication cell.
The publisher creates both files atomically and never replaces an existing destination.
The output must remain outside source bundles, evidence directories, and selected configuration or input files.

## Interpretation limits

The old reports describe advertised identity and saved claims. They omit HTTP origin, ownership envelopes, and negative response bodies.
Offline verification cannot independently reconstruct or authenticate those omitted values.
The report does not attest the remote executable, device, model weights, or current availability.
The bundle's CPU validation is retained native evidence. It is not a new Linux replay or a new numerical comparison.
Source hashes detect byte changes relative to the selected files. They are not trusted signatures.

The model, feature pipeline, server endpoints, and runtime guards remain unchanged.
No training, GPU execution, new inference, or final-test observation read belongs to report generation.
