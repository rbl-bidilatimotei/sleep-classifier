# Notebook 52: operator HTTP lifecycle audit

Execution and review date: 2026-12-10.
The [saved audit report](report.json) passes all eleven cases across twelve requests, including readiness.
The executed notebook records the expected live HTTP responses and no errors.

## Findings

Competing starts are rejected. Wrong owners cannot finish or cancel the active session.
Future and stale sequence requests are rejected. Correct owner cancellation still succeeds at sequence one.
This supports preservation of ownership and sequencing across rejected probes.
The old owner is rejected after cancellation. A fresh zero-duration session starts and finishes normally.

The audit submits no sensor observations and requests no prediction epochs.
Cancellation does not claim successful session completion. Only the fresh recovery session supplies terminal integrity.
That session reports unchanged weights, evaluation mode, and no gradients.
Its reported state hash matches the earlier saved HTTP replay's integrity record.

## Independent review and limits

The expected manifest digest, bundle identifier, checkpoint hash, and declared runtime match the retained local CPU bundle.
Case order, expected and actual statuses, pass flags, request bound, completed counters, and zero retry/cleanup counts agree.
The client validates exact error bodies during execution. The saved report omits those bodies and ownership envelopes.
The review cannot independently reconstruct request ownership, prove those omitted bodies, or attest the server executable or device.
The declared CPU runtime is expected local metadata. Integrity remains a server claim.
No live requests, model restoration, training, GPU use, or final-test observation reads occurred during this review.
The original operator run used live local HTTP, as recorded in the notebook.

The original source notebook and HTML are preserved in `artifacts/recovery/http-lifecycle-operator-2026-12-10`.
The tracked notebook resets its live flag, clears outputs, and retains benign operator metadata.

## Next milestone

Consolidate validated bundle, successful HTTP replay, and lifecycle evidence into one local acceptance report.
Build it offline with source hashes, clear scope limits, and an exportable static HTML page.
Avoid another live audit or model experiment for this step. Keep the model and final test fixed.
