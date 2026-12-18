# Repeatable HTTP session acceptance

The client checks the existing single-session API with bounded, label-free events.
It preserves the fixed model and never restores a checkpoint in the client.
Notebook 50 explains each step. Source flags default to false.

## What the report proves

The client validates local bundle files and input events before contacting the service.
It requires readiness, ordered event sequences, a stable ownership token, and valid response records.
It checks advertised bundle and checkpoint identity, completed epoch order, prediction distributions, and terminal counters.
The saved `report.json` binds the expected manifest, canonical input events, and exact token-free `responses.jsonl` bytes.

A passed report means the HTTP session contract completed against the expected advertised identity.
It does not attest the remote executable, device, model weights, or numerical agreement with an independent model.
`declared_device` and `expected_runtime` describe local bundle metadata. They are not remote measurements.
`server_reported_integrity` is a validated server claim. CPU backend parity remains notebook 49's separate evidence.
The synthetic session produces two predictions and one coverage skip. It does not measure clinical accuracy.

## Start the matching service

1. Install the locked client dependencies.

```bash
uv sync --locked --inexact --group service --group notebook --extra cpu
```

2. Use the retained notebook-49 image and readable bundle copy.
3. Run this command from the repository root in a separate terminal.

```bash
docker run --rm --name sleep-http-replay --read-only --tmpfs /tmp \
  --publish 127.0.0.1:8000:8000 \
  --mount type=bind,source="$PWD/artifacts/cpu-bundle-notebook/motion-seed42-fold01-cpu-v1.1/754533ad9492/run-01/bundle",target=/bundle,readonly \
  --mount type=bind,source="$PWD/configs/service-cpu-container.yaml",target=/run/service.yaml,readonly \
  --env SLEEP_SERVICE_CONFIG=/run/service.yaml \
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
  sleep-classifier:cpu-754533ad9492
```

The retained image matches the bundle's export revision, not the current replay-client revision.
A newer source checkout can observe this older service without restoring its model locally.
Do not rebuild the server at a new revision and disable its runtime guard.
For another bundle, select its corresponding runtime image and verified readable deployment copy.
Do not loosen permissions on the original private bundle. Use `CPUBundleDeployment` for a separate copy when needed.

## Run the client

1. Check the paths and origin in `configs/http-session-replay.yaml`.
2. Use a fresh `output_dir` for each intentional replay.
3. Run the acceptance command.

```bash
uv run --locked --no-sync --group service --extra cpu python -u \
  -m sleep_classifier.http_replay --config configs/http-session-replay.yaml --run
```

4. Read `report.json` and `responses.jsonl` in the selected output directory.
5. Stop the foreground container with Ctrl-C after the test.

Alternatively, enable `RUN_REPLAY` in notebook 50 after starting the matching server.
HTML generation skips operation cells. Report inspection makes no network requests and loads no model.
Notebook inspection checks response hashes and the expected bundle digest before presenting saved results.

## Bounds and recovery

Input files must contain one complete session, with start first and finish last.
The client validates every event before any HTTP request. Configured event, line, and response limits are mandatory.
The origin must use HTTP or HTTPS without credentials, query strings, fragments, or additional paths.
Environment proxies are disabled. Redirects, compressed replies, and automatic retries are disabled.
The configured timeout applies to HTTP operations; it is not a hard deadline for the entire replay.
Use a trusted loopback service. This client adds no public authentication or deployment security layer.

Local validation and readiness failures create no output directory. Correct the problem before retrying.
After event submission begins, failures preserve validated partial records and a sanitized failure report.
The server might have accepted an event whose response was lost. The client never retries or cancels automatically.
Do not rerun blindly. Stop your test server or wait for its idle expiry, then choose a fresh evidence directory.
Ownership tokens remain in memory. Saved evidence excludes envelopes and request headers.
This client does not negotiate reply recovery. Use the [opt-in recovering client](bounded-client-recovery.md) for that check.

## Automated checks

Synthetic tests cover malformed input, response limits, ownership, sequencing, identities, lifecycle, and ambiguous transport failures.
An in-process FastAPI integration restores only a random-weight CPU fixture and checks the complete example session.
CI uses this synthetic allowlist without datasets, external networking, Docker execution, training, or GPUs.
The manual container preflight records transport evidence separately from the numerical backend parity report.

Use the [offline verifier and notebook reuse policy](http-replay-evidence.md) for completed matching evidence.
Notebook 50 can reuse a verified report. The direct CLI retains its fresh-output rule.
