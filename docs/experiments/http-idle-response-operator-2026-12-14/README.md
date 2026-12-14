# Notebook 55: operator decisive-response audit

Execution and review date: 2026-12-14.
The [version-1.1 audit](report.json) passes six cases across seven requests and records no notebook errors.
The pure timing verifier accepts the saved record. Expected manifest, checkpoint, runtime metadata, and service-file hashes match local files.
Case order, statuses, counters, no-retry flags, and reported integrity agree. The reported state hash matches the saved HTTP replay.

## Timing conclusion

The wrong-owner request started at 1.005073 seconds and returned at 1.011871 seconds.
Readiness returned at 3.505572 seconds.
The decisive old-owner request started at 3.505577 seconds and returned at 3.508795 seconds.
Its cutoff is 4.005073 seconds, leaving 0.496278 seconds of margin.
Both window flags and the combined flag are true. This closes the missing-final-response evidence gap in notebook 54.
The old owner was rejected and a fresh zero-duration session completed. No sensors or prediction epochs were requested.

The result supports nonrefresh and expiry behavior under the declared three-second service configuration.
It does not independently attest that remote configuration, response authenticity, or the exact lazy-cleanup operation.
Integrity remains a server claim. The audit adds no accuracy result.

## Preservation and integration

The original report is immutable; version-1.0 evidence remains preserved separately.
The original executed source and HTML are backed up under `artifacts/recovery/http-idle-response-operator-2026-12-14`.
The tracked notebook resets its live flag, clears outputs, and retains benign operator metadata.
This review made no live service requests, model restores, training, GPU operations, or final-test observation reads.

PR55 consolidates PR54's audit and the timing fix into one main-branch change. PR54 is superseded, preserving its historical evidence.
Next: optionally include strictly validated idle evidence in the saved acceptance report while preserving legacy JSON and HTML bytes.
