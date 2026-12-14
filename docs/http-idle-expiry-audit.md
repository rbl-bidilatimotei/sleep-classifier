# Bounded HTTP idle-expiry audit

This audit checks ownership expiry and rejected-request nonrefresh under a declared short timeout.
Use a dedicated CPU service. The ordinary service's ten-minute timeout stays unchanged.
The model, API, feature pipeline, and reserved final test stay fixed.

## Start the dedicated CPU service

Install the locked client dependencies if needed:

```bash
uv sync --locked --inexact --group service --group notebook --extra cpu
```

Run the retained matching image in a separate terminal from the repository root:

```bash
docker run --rm --name sleep-idle-audit --read-only --tmpfs /tmp \
  --publish 127.0.0.1:8001:8000 \
  --mount type=bind,source="$PWD/artifacts/cpu-bundle-notebook/motion-seed42-fold01-cpu-v1.1/754533ad9492/run-01/bundle",target=/bundle,readonly \
  --mount type=bind,source="$PWD/configs/service-cpu-idle-audit.yaml",target=/run/service.yaml,readonly \
  --env SLEEP_SERVICE_CONFIG=/run/service.yaml \
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
  sleep-classifier:cpu-754533ad9492
```

The dedicated profile sets `idle_timeout_seconds: 3`. The client uses loopback port 8001.
Do not use the normal port 8000 service for this audit. Its longer timeout should fail the expiry expectation.
Keep the existing readable deployment copy and retained image. No new export, training, or GPU use is required.
The newer observer revision does not replace the server's exact bundle-runtime requirement.

## Run the audit

1. Check `configs/http-idle-expiry-audit.yaml` against the dedicated service.
2. Select a fresh output directory for an intentional new audit.
3. Run the explicitly enabled command.

```bash
uv run --locked --no-sync --group service --extra cpu python -u \
  -m sleep_classifier.http_idle_expiry_audit --config configs/http-idle-expiry-audit.yaml --run
```

Alternatively, enable `RUN_AUDIT` in notebook 54. Its default leaves setup and live requests disabled.
Notebook HTML generation skips the live requests and waits. Existing output is preserved without another run.
Stop the dedicated container with Ctrl-C after testing.

## Seven-request sequence

| Step | Expected behavior |
| --- | --- |
| Readiness | Compatible bundle available |
| Synthetic owner start | Matching identity, sequence becomes one |
| Wrong-owner finish around one second | 403 `invalid_owner` before the original idle deadline |
| Readiness around three and a half seconds | Bundle remains available after the declared idle interval |
| Former-owner finish | 409 `no_active_session` |
| Fresh recovery start | New ownership and matching identity |
| Recovery finish | Clean zero-duration session with zero emitted epochs |

The client records monotonic offsets relative to the accepted start response, not absolute clock timestamps.
For the three-second profile, it schedules the wrong-owner request around one second and readiness around three and a half seconds.
The post-idle response must finish before the wrong request could establish a refreshed three-second deadline.
Slow calls or late wakeups fail the timing window instead of producing a false pass.
The declared timeout must be between one and ten seconds. Planned waits total at most about twelve seconds.
Each wait is bounded and checked; a broken, backward, or incomplete clock/sleeper stops the audit.

Sensor time and wall time are separate. The synthetic session starts and ends at zero.
No sensor observations or prediction epochs are requested. Waiting does not create model history.

## Evidence and recovery

Local validation and readiness failures create no output directory.
After the first start attempt, failures retain a sanitized partial report and stop.
Reports include fixed case names, expected and actual statuses, relative timing, identity hashes, and the declared service-file hash.
They omit tokens, request headers, arbitrary response text, and absolute clock values.
The client never retries, cancels, or sends cleanup requests after an unexpected failure.
A failed initial start does not disturb another owner's active session.
Recover the dedicated server explicitly before another fresh-output attempt. Preserve failed or inconclusive evidence.

Only the fresh recovery session supplies terminal integrity. Expiry does not fabricate a completed sleep session.
The selected local service configuration is declared evidence; it does not attest the remote server's actual timeout.
The audit observes an expired owner followed by a fresh session. It does not independently identify which request performed lazy cleanup.
Its timing result is conditional on the dedicated service using the declared configuration.
Parallel races, durable lost-response recovery, and prediction accuracy remain outside this audit.
The existing saved acceptance page stays unchanged until this supplemental result is reviewed.

## Version-1.0 limitation and follow-up

The original readiness-only window does not bound the final old-owner response.
A late fifth request can return expiry after both deadlines and create a false nonrefresh inference.
Use the [version-1.1 response-window follow-up](http-idle-response-window.md) for a new complete timing run.
Keep the original report unchanged and interpret it as expiry/recovery observations with limited timing evidence.
