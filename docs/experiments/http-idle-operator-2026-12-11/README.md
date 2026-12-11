# Notebook 54: operator expiry and recovery observations

Execution and review date: 2026-12-11.
The [original version-1.0 report](report.json) records six passed cases across seven requests and no notebook errors.
The selected manifest, checkpoint, runtime metadata, and declared three-second service-file hash match local expected files.

## Observed result

The wrong-owner request started at 1.002737 seconds and returned at 1.009353 seconds.
The post-idle readiness response completed at 3.505221 seconds.
That is 0.497517 seconds before the earliest possible refreshed deadline derived from the wrong request.
The old owner was rejected. A fresh zero-duration session completed with clean reported integrity.
The audit submitted no sensors and requested no prediction epochs. No retries or cleanup requests occurred.

## Timing-proof limitation found during review

Version 1.0 bounds the readiness response but does not timestamp the final old-owner request.
A slow fifth request can arrive after a hypothetical refreshed deadline. Even an incorrectly refreshed server then returns expiry.
A deterministic one-second delay on only that request reproduces a false pass for both correct and refresh-bug services.
The new regression test fails against the old observer because no exception is raised.

The observed expiry and recovery remain valid protocol observations. Rejected-request nonrefresh is not fully proven by this report.
Do not reinterpret its readiness-only timing flag as a complete response-window proof.
No missing timestamp can be reconstructed from this saved report. The live audit must be repeated with stronger evidence.
The follow-up observer requires version-1.1 response timing and a fresh output directory.

## Preservation and scope

The original report is immutable. The original source notebook and HTML are backed up in `artifacts/recovery/http-idle-operator-2026-12-11`.
The tracked source clears outputs, disables live requests, and retains benign operator metadata.
This review made no live service requests, model restores, training, GPU operations, or final-test observation reads.
The report's integrity and declared service configuration remain claims, not independent remote attestation.
The model, normal service profile, endpoints, and runtime guard stay fixed.
