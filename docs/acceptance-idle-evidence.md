# Acceptance page with complete idle evidence

Notebook 55 supplies a complete version-1.1 idle audit, including the decisive old-owner response bound.
This milestone includes that evidence in the saved service acceptance page.
It is an offline report extension. It adds no live request, model run, training, or GPU operation.

## Backward-compatible selection

The original `service-acceptance-report.yaml` still selects the bundle, completed replay, and lifecycle evidence.
Its output stays at acceptance schema 1.0. Its JSON and HTML bytes remain unchanged for the same sources.

The new `service-acceptance-report-idle.yaml` adds `idle_config: http-idle-response-window.yaml`.
Selecting that optional path produces acceptance schema 1.1 with an `idle_expiry` section and extra provenance hashes.
The idle audit's own schema remains 1.1. These report versions are separate from unchanged event and model-bundle contracts.
The new destination preserves the original published report.

## Strict verification

`HTTPIdleEvidence.verify()` validates the entire saved idle report before it can enter the page.
It checks bounded strict JSON, exact fields and six-case order, status types, seven-request counters, and complete timing consistency.
It also checks expected CPU bundle identity, manifest/checkpoint hashes, declared runtime, service-file hash, selected timeout, and reported integrity.
Linked, oversized, malformed, incomplete, failed, or legacy readiness-only evidence is rejected.
Selected config and service bytes are pinned so stale settings cannot bind to a different file hash.

All three reports must agree on the exact expected manifest, checkpoint, runtime, and reported fixed-state integrity.
The builder snapshots all selected config, manifest, input, and report files before and after verification and rendering.
The extra idle report and declared service configuration receive their own SHA-256 provenance fields.
The publisher remains atomic and refuses output that overlaps any selected source.

## Preview or export

1. Keep the completed notebook-50, notebook-52, and notebook-55 evidence at their configured paths.
2. Keep the original expected bundle files available for hash inspection.
3. Open notebook 56 and run the safe preview cells.
4. Leave the service stopped; no live check is needed.

For an intentional new export, select a fresh output directory and run:

```bash
uv run --locked --no-sync --group service --extra cpu python -u \
  -m sleep_classifier.service_acceptance_report \
  --config configs/service-acceptance-report-idle.yaml --run
```

Alternatively, enable `RUN_EXPORT` in notebook 56. Setup and publication are disabled by default.
Notebook HTML generation skips the command cells and saves only its read-only preview.
The standalone page contains no scripts or remote assets. The iframe isolates notebook preview styles.

## Read the idle section

The page shows the six saved cases, the dedicated declared timeout, and exact relative timing values.
The static timeline marks the wrong-owner request, original idle boundary, decisive response, and possible refreshed deadline.
The positive gap after the decisive response is the remaining proof-window margin.
These are wall-clock offsets from the original owner start response. They are not sensor timestamps or model history.
The service-file hash binds selected local bytes. It does not attest the server's actual configuration.
The page cannot independently identify which request performed lazy cleanup.
Only the fresh recovery session supplies terminal integrity; the expired session does not claim successful completion.

This view validates saved claims. It does not authenticate evidence with signatures or independently attest remote code, device, model weights, origin, or ownership.
The existing native CPU parity record remains historical evidence and adds no new accuracy or Linux-replay result.
The model, normal service profile, endpoints, and final-test policy remain unchanged.

## Next larger milestone

After this evidence view is reviewed, move to bounded response-loss recovery.
First specify owned-request retry semantics and fault controls. Then implement the smallest cache and client behavior supported by that contract.
Lost start responses, bounded retention, cancellation, and source-runtime packaging need explicit treatment before automatic retry is introduced.
That work is separate from this report extension and can be split across focused PRs.
