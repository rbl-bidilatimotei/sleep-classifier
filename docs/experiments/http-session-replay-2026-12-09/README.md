# Notebook 50: operator HTTP acceptance review

Execution and review date: 2026-12-09.
The saved [report](report.json) passes seventy-six events and retains five [response records](responses.jsonl).
The service emitted two predictions, one sensor-coverage skip, and a clean finish.
It reported unchanged model state, evaluation mode, and no gradients.

## Independent checks

The expected manifest digest matches the local immutable CPU bundle.
The checkpoint identifier matches its manifest and the start response.
The canonical input digest matches the tracked synthetic session.
The response-file digest matches its exact bytes. Every record passes its existing output schema.
Session identities, terminal counts, and reported integrity agree across the report and response records.
Both files equal the 2026-12-08 engineering preflight exactly, including all prediction probabilities.
This supports repeatability of HTTP CPU serving. It adds no sleep-stage accuracy result.

The report observes advertised bundle and checkpoint identity. It does not independently attest the server executable or device.
No separate model restoration or inference ran during this review.
No training, GPU use, or final-test observation reads occurred.

## Rerun findings

The latest interactive notebook-50 operation failed with `output_exists` after the saved run already existed.
This is the intended CLI guard. It prevents replacement of completed evidence and submits no further events.
The HTML exporter skips operation cells. Its clean inspection output does not imply the interactive operation succeeded again.
The original executed source and HTML are backed up under `artifacts/recovery/http-session-operator-2026-12-09`.

Notebook 49 also records rejected export and Docker attempts after its operation flags were re-enabled from newer source.
Its immutable bundle requires the retained matching server image, `sleep-classifier:cpu-754533ad9492`.
Those rejected attempts do not invalidate the original export. Do not disable the loader's runtime guard.
Both source notebooks now clear outputs and disable their operation flags.

## Next milestone

Add an offline acceptance-evidence verifier and an explicit cached-report reuse guard.
Verify inputs, manifest, records, hashes, chronology, and counters before reusing completed evidence.
The notebook should distinguish verified reuse from a new network run. Failed or mismatched evidence must stop without a retry.
Keep the CLI's fresh-output rule, fixed model, and reserved final test.
