# Offline HTTP evidence and safe notebook reuse

Notebook 50's completed operator session passes. A later interactive rerun correctly stops at the existing output directory.
The CLI must keep that protection. Repeated notebook inspection should not require another network session.

## Verify saved evidence

Keep the original report, response file, synthetic inputs, and expected bundle together through the configured paths.
Run the read-only verifier:

```bash
uv run --locked --no-sync --group service --extra cpu python -u \
  -m sleep_classifier.http_replay_evidence --config configs/http-session-replay.yaml
```

The command writes no files and creates no HTTP client. It restores no model and requires no running service.
It checks bounded report and response files, exact report fields, expected bundle hashes, and canonical input identity.
It also checks response schemas, lifecycle order, epoch chronology, identities, counters, and reported terminal integrity.
Saved JSONL uses an eightfold byte allowance for lossless JSON serialization expansion. HTTP wire limits remain unchanged.
Failed, incomplete, changed, or incompatible evidence raises an error. Symlinked evidence paths are rejected.
Changing transport timeout settings does not invalidate historical inference evidence. The report retains the original timeout.

## Notebook run policy

Notebook 50 exposes `RUN_REPLAY` and `REUSE_VERIFIED_REPORT`.
The shared `HTTPReplayRunPlan` guard makes this decision before any CLI invocation:

| State | Action |
| --- | --- |
| Output absent; execution disabled | Inspect only |
| Output absent; execution enabled | Submit one new session through the strict CLI |
| Completed matching output; reuse enabled | Verify and reuse without HTTP requests |
| Completed output; reuse disabled | Stop and require a fresh output directory |
| Existing incomplete, failed, or mismatched output | Stop without writing or submitting events |

Notebook 51 demonstrates offline verification and displays the proposed action. It never submits events.
The guard reports reuse explicitly. It does not label reused evidence as a fresh service test.
The direct HTTP replay CLI still rejects every existing destination. No automatic retry or overwrite was added.
For an intentional new session, select a fresh output path and start the server image that matches the bundle.
Do not delete completed evidence to make a notebook rerun succeed.

## Limits

The checks establish consistency with local expected files. They do not authenticate those files against a trusted signature.
The old response file omits ownership envelopes and request-to-record associations.
Offline verification cannot independently prove HTTP ownership, sequence headers, or exact per-request emission timing.
It can check aggregate chronological feasibility against submitted watermarks and the explicit session end.
The report does not record its HTTP origin, so the verifier does not bind it to a current service address.

`expected_runtime` and `declared_device` describe local bundle metadata. They are not remote measurements.
`server_reported_integrity` remains a server claim. No independent executable, device, or model-state attestation is added.
The numerical CPU parity proof remains separate in notebook 49.
No training, GPU execution, new export, or final-test observation read belongs to this milestone.
