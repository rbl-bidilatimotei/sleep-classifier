# Frozen CPU recovery audit

Notebook 60 prepares the matching runtime package and runs the operator audit on explicit opt-in.
Its default settings inspect local paths and saved evidence without starting the service.

## Prepare a matching pair

The retained CPU bundle pins revision `754533ad9492`. That revision predates server receipts.
Use the reviewed audit revision for both the new CPU export and the service wheel.
The recovery export selects seed 42, fold 01, and the same recorded development references.
The existing exporter checks CPU parity against the saved MPS outputs. It runs only CPU inference.

1. Select the reviewed audit commit in a clean checkout.
2. Install the locked CPU group with `uv sync --locked --inexact --group service --extra cpu`.
3. Inspect the export plan using the command below.
4. Use the dedicated recovery identifier and a fresh destination.
5. Build the wheel at the same commit.

Inspect the export plan:

```bash
uv run --locked --no-sync python - <<'PYPLAN'
from pathlib import Path
from sleep_classifier.bundle_export import EvaluationBundleExporter

exporter = EvaluationBundleExporter(Path("configs/cpu-recovery-bundle.yaml"))
plan = exporter.plan()
print({key: plan[key] for key in ("runtime", "bundle_id", "fold", "device")})
PYPLAN
```

Run these preparation commands when ready to create the CPU export:

```bash
uv run --locked --no-sync python -m sleep_classifier.bundle_export \
  --config configs/cpu-recovery-bundle.yaml --export
uv build --wheel --out-dir artifacts/cpu-recovery-runtime/dist
uv run --locked --no-sync python scripts/check_recovery_package.py \
  --bundle artifacts/evaluation-bundles/motion-seed42-fold01-cpu-recovery-v1.1 \
  --wheel artifacts/cpu-recovery-runtime/dist/sleep_classifier-0.1.0-py3-none-any.whl \
  --expected-revision "$(git rev-parse HEAD)"
```

The check compares the source checkpoint, fold, model metadata, and development references against the archived export.
It checks exact bundle and wheel revisions, the build-context lock digest, package contents, and recovery modules.
The audit records the verified wheel hash. The running service must use that wheel.

Follow the [CPU packaging procedure](cpu-bundle-validation.md) to prepare a separate read-only deployment copy.
Use the matching image for the Linux parity probe and the loopback HTTP service.
Keep the earlier exports and wheels available for their recorded evidence.
The runtime loader will still check the installed revision at service startup.

## Audit design

Run a healthy control and one fault case against the same CPU service and the checked-in 76-event synthetic session.
The observer drops one successful prediction reply from the recovering client.
The server receives the original request and the sole retry through its normal API.

| Evidence | Required result |
| --- | --- |
| Healthy control | 76 accepted events, zero retries |
| Fault run | 76 accepted events, 77 event requests, one retry |
| Server receipt | Valid replay flag and the exact original reply bytes |
| Request identity | Same origin, method, owner, sequence, and request bytes on the two attempts |
| Client output | Same ordered predictions and completion record as the control, delivered once |
| Integrity | Weights unchanged, evaluation mode, and no gradients |
| Report | New evidence format and destination, with counters and hashes |

Keep the fault in the operator observer. Use no fault endpoint in the service.
Record counts and safe identifiers in the report. Keep tokens, raw request bodies, and discarded reply bytes in memory.
The audit takes no accuracy measurement and uses no final-test data.

## Start the matching Docker service

Run this from the same commit that produced the dedicated bundle and wheel.
The commands use a separate build context and a read-only deployment bundle.
The commands run the [Linux parity probe](cpu-bundle-validation.md#build-the-matching-image-and-verify-linux-inference)
with the new bundle and image before starting the service.

```bash
revision=$(git rev-parse --short=12 HEAD)
context="$PWD/artifacts/cpu-recovery-runtime"
wheel="$context/dist/sleep_classifier-0.1.0-py3-none-any.whl"
bundle="$PWD/artifacts/evaluation-bundles/motion-seed42-fold01-cpu-recovery-v1.1"
uv run --locked --no-sync python scripts/check_recovery_package.py \
  --bundle "$bundle" --wheel "$wheel" --expected-revision "$(git rev-parse HEAD)"
cp Dockerfile pyproject.toml uv.lock .dockerignore "$context/"
docker build --tag "sleep-classifier:cpu-recovery-$revision" "$context"
uv run --locked --no-sync python - <<'PYDEPLOY'
from pathlib import Path

from sleep_classifier.bundle_deployment import CPUBundleDeployment
from sleep_classifier.bundle_export import EvaluationBundleExporter
from sleep_classifier.cpu_replay_probe import CPUReplayProbe

source = Path("artifacts/evaluation-bundles/motion-seed42-fold01-cpu-recovery-v1.1")
destination = Path("artifacts/cpu-recovery-runtime/deployment-bundle")
if not destination.exists():
    CPUBundleDeployment(source, destination).prepare()
replay = destination.parent / "parity-replay.json"
if not replay.exists():
    exporter = EvaluationBundleExporter(Path("configs/cpu-recovery-bundle.yaml"))
    CPUReplayProbe.create_replay(source, exporter.source.fold_dir, replay)
PYDEPLOY
diff -qr "$bundle" "$context/deployment-bundle" &&
docker run --rm --read-only --tmpfs /tmp \
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
  --mount "type=bind,source=$context/deployment-bundle,target=/bundle,readonly" \
  --mount "type=bind,source=$context/parity-replay.json,target=/replay.json,readonly" \
  "sleep-classifier:cpu-recovery-$revision" python -m sleep_classifier.cpu_replay_probe \
    --bundle /bundle --replay /replay.json &&
docker run --rm --read-only --tmpfs /tmp \
  --publish 127.0.0.1:8000:8000 \
  --env SLEEP_SERVICE_CONFIG=/run/service.yaml \
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
  --mount "type=bind,source=$context/deployment-bundle,target=/bundle,readonly" \
  --mount "type=bind,source=$PWD/configs/service-cpu-container.yaml,target=/run/service.yaml,readonly" \
  "sleep-classifier:cpu-recovery-$revision"
```

Check readiness in a second terminal with `curl --fail http://127.0.0.1:8000/readyz`.
An HTTP 200 confirms readiness. The start response supplies the advertised bundle and checkpoint identity.
The selected wheel hash records the operator's packaging input. HTTP does not independently attest the image.

## Run notebook 60

1. Open `notebooks/60_frozen_cpu_recovery_audit.ipynb` in the project kernel.
2. Run the inspection cells first.
3. Enable `PREPARE_PACKAGE` to create the dedicated export and wheel if they are missing.
4. Start the matching service with the procedure above.
5. Enable `RUN_AUDIT` and execute the live audit cell.
6. Review the saved comparison in the final cell.

The live cell runs the following CLI:

```bash
uv run --locked --no-sync python scripts/run_cpu_recovery_audit.py \
  --bundle artifacts/evaluation-bundles/motion-seed42-fold01-cpu-recovery-v1.1 \
  --wheel artifacts/cpu-recovery-runtime/dist/sleep_classifier-0.1.0-py3-none-any.whl \
  --run-id run-01 --port 8000 --run
```

Success publishes `artifacts/cpu-recovery-audit/run-01/report.json` atomically.
A failed run publishes no success report and can leave an active server session.
Restart the dedicated test service if needed before retrying. Use a fresh run identifier after a successful run.
HTML execution skips package preparation and live requests.

Synthetic CPU tests check output parity and reject changed receipt metadata or bytes.
The operator run supplies the frozen-bundle and matching-image evidence separately.
