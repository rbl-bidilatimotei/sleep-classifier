# Final CPU operator handoff

This handoff covers one controlled evaluation on loopback with the frozen model.
Use the retained Docker image, verified read-only bundle, and service config as one set.
Keep the final test reserved. No training or GPU is necessary.

## Collect the handoff

1. Open the [reviewer demo](demo/README.md) for the development results and service evidence.
2. Verify the [acceptance ZIP](experiments/offline-acceptance-release/README.md#reviewer-checklist) against its release record.
3. Obtain the retained CPU images and verified deployment copies from the operator.
4. Record the image ID and bundle manifest digest for each set before use.

The ZIP contains evidence. Obtain the runtime images and model bundles separately.
Use the [readiness review](deployment-readiness.md) for the API contract and limits for wider deployment.

| Set | Runtime source revision | Bundle |
| --- | --- | --- |
| Recovery enabled | `3e274662d0e21d117b3eb615552d657c7d839390` | `motion-seed42-fold01-cpu-recovery-v1.1` |
| Baseline rollback | `754533ad9492284e3cf9effe7079dd6628893066` | `motion-seed42-fold01-cpu-v1.1` |

Both sets use the same checkpoint digest. The baseline image predates negotiated receipts.
Use its matching bundle and the original [container service config](../configs/service-cpu-container.yaml).
Keep the exact runtime guard enabled.

## Run the CPU smoke test

Run this block with Bash from the checkout root. Install the locked CPU client dependencies first.

```bash
uv sync --locked --inexact --group service --extra cpu
```

Set `profile` to `recovery` for the acceptance check or `baseline` for the rollback rehearsal.
Set `image_id` to the recorded local Docker image ID.
Adjust the bundle path if the verified deployment copy is elsewhere.
Port 18080 must be free. The block starts and stops only its own container.

```bash
(
  set -eu
  profile=recovery
  image_id=sha256:REPLACE_WITH_RETAINED_IMAGE_ID
  port=18080
  config="$PWD/configs/service-cpu-container.yaml"

  case "$profile" in
    recovery)
      revision=3e274662d0e21d117b3eb615552d657c7d839390
      manifest_sha=7df3fcd50714c9460562001a8e714098619ccfe8533287f2f05e4240a9ebf2c0
      bundle="$PWD/artifacts/cpu-recovery-runtime/deployment-bundle"
      ;;
    baseline)
      revision=754533ad9492284e3cf9effe7079dd6628893066
      manifest_sha=2676330731b94a043170699490cd81a73e0765528a306b58e84136f6b8649f5f
      bundle="$PWD/artifacts/cpu-bundle-notebook/motion-seed42-fold01-cpu-v1.1/754533ad9492/run-01/bundle"
      ;;
    *) echo "Use recovery or baseline" >&2; exit 1 ;;
  esac

  python3 -S - "$bundle/manifest.json" "$manifest_sha" <<'PY'
import hashlib
import sys
from pathlib import Path

if hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest() != sys.argv[2]:
    raise SystemExit("Bundle manifest does not match the retained set")
PY

  mkdir -p artifacts/final-cpu-handoff
  run_dir=$(mktemp -d "$PWD/artifacts/final-cpu-handoff/$profile.XXXXXXXX")
  container=$(docker run --detach --rm --pull never --read-only --tmpfs /tmp \
    --publish "127.0.0.1:$port:8000" \
    --mount "type=bind,source=$bundle,target=/bundle,readonly" \
    --mount "type=bind,source=$config,target=/run/service.yaml,readonly" \
    --env SLEEP_SERVICE_CONFIG=/run/service.yaml \
    --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 "$image_id")
  trap 'status=$?; if [ "$status" -ne 0 ]; then docker logs "$container" >&2 || true; fi
    docker stop "$container" >/dev/null || true' EXIT

  docker exec -i "$container" python - "$revision" <<'PY'
import json
import sys
from importlib.resources import files

identity = json.loads(files("sleep_classifier").joinpath("_bundle_runtime.json").read_text())
if identity["source_revision"] != sys.argv[1]:
    raise SystemExit("Installed runtime does not match the retained set")
PY

  origin="http://127.0.0.1:$port"
  curl --noproxy '*' --fail --silent --show-error --max-time 2 \
    --retry 10 --retry-all-errors --retry-max-time 30 "$origin/healthz"
  curl --noproxy '*' --fail --silent --show-error --max-time 2 "$origin/readyz"

  python3 -S - "$origin" "$bundle" "$run_dir" <<'PY'
import json
import sys
from pathlib import Path

origin, bundle, run_dir = sys.argv[1:]
run_path = Path(run_dir)
settings = {
    "base_url": origin,
    "events_path": str(Path("examples/raw-session/session.jsonl").resolve()),
    "bundle_dir": bundle,
    "output_dir": str(run_path / "replay"),
    "request_timeout_seconds": 10,
    "max_events": 1000,
    "max_line_bytes": 4096,
    "max_response_bytes": 262144,
}
(run_path / "smoke.yaml").write_text(json.dumps(settings), encoding="utf-8")
PY

  uv run --locked --no-sync --group service --extra cpu python -u \
    -m sleep_classifier.http_replay --config "$run_dir/smoke.yaml" --run

  python3 -S - "$run_dir/replay/report.json" "$manifest_sha" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_bytes())
expected = {
    "status": "passed",
    "declared_device": "cpu",
    "expected_manifest_sha256": sys.argv[2],
    "accepted_events": 76,
    "predicted_epochs": 2,
    "skipped_epochs": 1,
    "automatic_retries": 0,
    "observed_bundle_match": True,
    "observed_checkpoint_match": True,
}
mismatches = [key for key, value in expected.items() if report.get(key) != value]
if mismatches:
    raise SystemExit(f"CPU smoke failed: {', '.join(mismatches)}")
print(f"CPU smoke passed: {report['bundle_id']} (76 accepted, 2 predicted, 1 skipped)")
PY
)
```

Retain the token-free `replay/report.json` and `replay/responses.jsonl` from the fresh run directory.
The replay validates completion and the advertised bundle and checkpoint identities.
It uses synthetic events and supplies no accuracy measurement.
The [saved recovery audit](experiments/cpu-recovery-operator-2026-12-16/README.md) separately covers one lost reply.

## Smoke and rollback rehearsal result

The handoff rehearsal started the retained recovery image, ran the smoke test, and stopped that container.
The baseline image then passed the same test on the same loopback port.

| Set | Liveness and readiness | Accepted events | Predicted epochs | Coverage skips |
| --- | --- | ---: | ---: | ---: |
| Recovery enabled | Both 200 | 76 | 2 | 1 |
| Baseline rollback | Both 200 | 76 | 2 | 1 |

Both reports matched the expected bundle and checkpoint and verified the retained response-file digests.
Both servers reported unchanged weights, evaluation mode, and zero gradients.
The rehearsal used an isolated port. It left any operator-managed evaluation outside the test.

## Roll back the running evaluation

1. Stop submitting new sessions when readiness, identity, or smoke checks fail.
2. Let the active client finish if it can confirm its next sequence.
3. Preserve the observed status and any smoke report.
4. Stop the evaluation container under the operator's control.
5. Select the previously verified image ID, matching bundle, and config together.
6. Run the smoke block with that set before restoring the evaluation.
7. Start the verified set on the evaluation port with the [matching service procedure](http-session-replay.md#start-the-matching-service).
8. Check both health endpoints on the evaluation port before resuming.
9. Start a fresh session. Restart discards the old owner token, sequence, and receipt.

When rolling back to the baseline, clients must treat missing recovery acknowledgement as recovery unavailable.
If the restored set also fails, leave the evaluation stopped. Retain the report for the operator.
