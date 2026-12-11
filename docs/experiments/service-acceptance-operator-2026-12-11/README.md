# Notebook 53: operator service acceptance report

Execution and review date: 2026-12-11.
The [review record](operator-review.json) confirms successful offline verification and JSON/HTML publication.
Both exported files match the earlier engineering preflight byte for byte.

The page combines seventy-six accepted replay events, two saved predictions, one coverage skip, and eleven passed lifecycle cases.
The review rebuilds the summary and HTML with HTTP clients, checkpoint restoration, and runtime validation forbidden.
The expected source files stay unchanged. No live requests, inference, training, GPU use, or final-test observation reads occurred.
The page remains a saved-evidence view. It adds no live readiness, remote attestation, or new accuracy result.

The original notebook has no execution errors. Its preview emitted an IPython recommendation to use IFrame.
The tracked notebook now uses the native IFrame display class with the same sandbox and escaped srcdoc.
This removes the recommendation without changing the standalone page or adding remote content.

The original executed source and HTML are preserved under `artifacts/recovery/service-acceptance-operator-2026-12-11`.
The tracked source clears outputs, disables publication, and preserves benign operator metadata.
The original published JSON and HTML remain unchanged in `artifacts/service-acceptance-report/run-01`.

Next: a bounded idle-expiry audit against a dedicated short-timeout CPU service.
Verify rejection of a wrong owner before expiry, post-idle ownership release, and a fresh zero-duration recovery session.
Use an explicit timing window so slow calls cannot create a false pass. Keep the model and final test fixed.
