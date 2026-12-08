# Notebook 49: operator CPU export and Linux replay

Execution date: 2026-12-07. Review date: 2026-12-08.
The default operator bundle is `motion-seed42-fold01-cpu-v1.1` at revision `754533ad9492284e3cf9effe7079dd6628893066`.
This run uses the same fixed seed-42 fold-01 checkpoint and saved transforms as the engineering preflight.

## Findings

The [native export](bundle-verification.json) and [Linux replay](linux-replay.json) pass all 4,587 development epochs.
Native CPU maximum probability difference is 1.0728836059570312e-6 against the recorded MPS predictions.
Linux CPU maximum difference is 1.0132789611816406e-6. Both remain below the unchanged 2e-6 tolerance.
Class disagreements are zero. Histories and reset reasons match.
Weights and buffers stay fixed, evaluation mode remains enabled, and no gradients are created.
No training or GPU execution occurred, and the final-test observations stayed reserved.

The native export retains twenty-nine history starts and 4,101 full-context epochs.
Its probability difference and canonical replay digest match the earlier engineering preflight.
This supports repeatability of CPU migration. It adds no new accuracy or F1 result.

## Evidence identity

The [bundle manifest](bundle-manifest.json) passes file-integrity inspection.
Its digest matches the export verification and Linux report.
The Linux report's replay-file digest matches the saved JSON bytes.
Recomputing the canonical request/response digest also matches the manifest's CPU validation evidence.
The copied deployment bundle matches the original manifest.

Linux execution used aarch64, Python 3.11.18, and PyTorch 2.15.0+cpu.
The matching image is `sleep-classifier:cpu-754533ad9492`.
The raw replay remains a local artifact; only aggregate evidence is tracked here.
The notebook directly verifies model replay in the container. It does not persist an HTTP acceptance report.
The earlier engineering preflight separately checked Docker FastAPI predictions; these are distinct results.

## Reuse and next milestone

The default output now contains an immutable completed export. Source run flags are reset to false.
The original executed notebook and HTML are backed up under `artifacts/recovery/cpu-bundle-operator-2026-12-08`.
Cached inspection remains available after later source commits. Actual restoration needs the matching runtime revision.
A new export requires a fresh identifier and matching wheel/image.

Next: a bounded HTTP replay client with readiness checks, ordered events, response validation, and token-free evidence.
It can reuse this bundle through its matching running image, without restoring a model in the client or exporting another checkpoint.
