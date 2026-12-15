# Frozen CPU recovery audit

This draft prepares the matching runtime package and defines what the operator audit must measure.
The packaging preflight reads file hashes and metadata. The live audit harness remains pending.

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
uv build --wheel --out-dir dist
uv run --locked --no-sync python scripts/check_recovery_package.py \
  --bundle artifacts/evaluation-bundles/motion-seed42-fold01-cpu-recovery-v1.1 \
  --wheel dist/sleep_classifier-0.1.0-py3-none-any.whl \
  --expected-revision "$(git rev-parse HEAD)"
```

The check compares the source checkpoint, fold, model metadata, and development references against the archived export.
It checks exact bundle and wheel revisions, the build-context lock digest, package contents, and recovery modules.
Save the reported wheel hash with the audit evidence.
Use only that verified wheel in the Docker build context.

Follow the [CPU packaging procedure](cpu-bundle-validation.md) to prepare a separate read-only deployment copy.
Use the matching image for the Linux parity probe and the loopback HTTP service.
Keep the earlier exports and wheels available for their recorded evidence.
The runtime loader will still check the installed revision at service startup.

## Audit design

Run a healthy control and one fault case against the same CPU service and the checked-in 76-event synthetic session.
The operator audit should inject a one-time response loss in the observer after a successful prediction-emitting event.
The server should receive the original request and the sole retry through its normal API.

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
