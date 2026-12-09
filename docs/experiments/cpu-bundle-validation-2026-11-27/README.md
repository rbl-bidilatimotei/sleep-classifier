# Frozen CPU bundle and Docker prediction validation

Execution date: 2026-11-27. Evidence reviewed and completed on 2026-12-07 after the interrupted session.
The saved reports were checked against the bundle's file hashes, manifest identity, and canonical replay identity during review.
The measured runtime revision is `7bf16a08221f4f16d084926c3b345409090b37b1`.
No training or GPU execution occurred. The three reserved final-test participants remained untouched.

## Fixed-model acceptance

The original seed-42 fold-01 checkpoint and fitted transforms remain unchanged.
The reference probabilities are the previously saved MPS outputs. MPS was not run again.
The [bundle verification](bundle-verification.json) records the source identities and two CPU acceptance passes.
The [CPU manifest](bundle-manifest.json) records version 1.1, the checkpoint digest, and accepted backend evidence.
The old version-1.0 MPS contract was not broadened or relabeled.

| Check | Native Mac CPU export | Linux container CPU replay |
| --- | ---: | ---: |
| Compared development epochs | 4,587 | 4,587 |
| Maximum probability difference from saved MPS | 1.0728836059570312e-6 | 1.0132789611816406e-6 |
| Acceptance tolerance | 2e-6 | 2e-6 |
| Class disagreements | 0 | 0 |
| Histories and reset reasons | Match | Match |
| Weights and buffers | Unchanged | Unchanged |
| Gradients | None | None |

The native export compares the sanitized checkpoint and the restored package before publication.
It preserves twenty-nine history starts and 4,101 full-context epochs.
These are numerical-equivalence checks. They do not improve the model's accuracy or F1.
The selected fold remains an evaluation example, not a deployment-model selection.

## Isolated Linux replay

The [complete Linux report](linux-replay.json) passes on Linux/aarch64 with Python 3.11.18 and PyTorch 2.15.0+cpu.
The container ran with networking disabled and a read-only root filesystem.
It mounted only a copied CPU bundle and a label-free prepared development replay.
The original raw data, prepared feature directories, source checkout, and Git were not mounted.

The replay is bound by the exact manifest, saved prediction CSV, and canonical request/response row hashes.
Its expected outputs are recorded model predictions, not sleep-stage ground truth.
All rows, probabilities, classes, histories, resets, and model integrity passed.
This verifies the measured Linux/ARM64 profile. It is not a claim about every CPU or operating system.

## FastAPI serves predictions in Docker

The [HTTP prediction report](http-prediction-smoke.json) passes against the actual frozen CPU model in the container.
Readiness returns HTTP 200 with `ready: true`.
All 76 synthetic events pass through the owned, sequenced HTTP interface.
The session emits five records: start, two predictions, one coverage skip, and finish.
The largest probability difference from the native CPU raw-session runner is 1.043081283569336e-7.
All other response fields match, including histories and final integrity.
Weights stay fixed, evaluation mode remains enabled, and no gradients are created.
The synthetic example has no target labels; its predicted classes cannot establish accuracy.
The test container was removed afterward.

## Reuse and replication

The retained bundle is under `artifacts/cpu-bundle-preflight/bundles/motion-seed42-fold01-cpu-preflight-v1.1`.
Its matching image is `sleep-classifier:cpu-7bf16a0`.
Readable deployment inputs are under `artifacts/cpu-bundle-preflight/docker-inputs`.
The original private bundle was preserved; a separate readable copy was mounted read-only.

Use the retained matching image with this bundle after later source commits.
For another source revision, publish a new bundle identifier and build its matching wheel and image.
The source notebook's default `motion-seed42-fold01-cpu-v1.1` output remains unused.
See [the reproducible workflow](../../cpu-bundle-validation.md) and notebook 49 for operator-controlled export and Linux checks.
Large replay rows and model files remain local artifacts. Only aggregate verification evidence is tracked here.


## Completion checks on 2026-12-07

320 selected synthetic tests pass, including the notebook's operation gates and report-only behavior.
Ruff and whitespace checks pass. Notebook 49 passes fresh-kernel report-only execution.
The final runtime wheel includes all six required schemas and passes identity and RECORD validation.
No CPU model export or Docker prediction replay was repeated during this completion review.
The original measured bundle, matching wheel, and image remain retained under the recorded revision.
