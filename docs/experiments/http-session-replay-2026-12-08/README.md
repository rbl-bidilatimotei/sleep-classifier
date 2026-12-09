# HTTP replay client: synthetic container preflight

Execution and review date: 2026-12-08.

## Result

The new bounded HTTP client completed the example session against the retained notebook-49 CPU image.
All seventy-six input events received validated replies. The service emitted five records: start, two predictions, one skip, and finish.
The [acceptance report](report.json) records the expected manifest, checkpoint, canonical input digest, and response-file digest.
The [response file](responses.jsonl) contains synthetic predictions and lifecycle records, without ownership envelopes or tokens.
The [container check](container-check.json) identifies the retained image and confirms removal of the temporary test container.

The container used read-only mounts, a read-only root filesystem, and an ephemeral loopback port.
The server image was `sleep-classifier:cpu-754533ad9492`, matching the original operator bundle's runtime revision.
The client ran from the newer HTTP replay working branch. It inspected bundle metadata without restoring a local model.
No replacement export, training, GPU execution, or final-test observation read was needed.
The default notebook output `artifacts/http-session-replay/run-01` remains fresh for operator testing.

## Interpretation

The HTTP session protocol passed, including ownership, sequencing, identities, epoch completion, and terminal counters.
The service reported unchanged weights, evaluation mode, and no gradients.
These are protocol observations and server integrity claims. They are not independent executable or device attestation.
No probability comparison against a separately restored model ran during this test.
Notebook 49's native and Linux parity checks remain the evidence for CPU numerical agreement.
The synthetic input adds no sleep-stage accuracy result.

The synthetic CI selection passes 401 tests, including malformed replies, transport failures, and a real CPU FastAPI fixture.
Ruff, whitespace checks, and fresh-kernel report-only notebook execution also pass.
The source notebook remains output-free and leaves session submission disabled.
